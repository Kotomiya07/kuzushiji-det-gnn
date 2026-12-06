/**
 * kuzushiji-det-gnn Browser Character Detection Demo
 * Model: Run 1 last_ema (ConvNeXt-Small + FPN P2 + CenterNet-P2), detection-only ONNX.
 * Inference: ONNX Runtime Web — WebGPU primary, automatic WASM fallback.
 * Preprocessing & CenterNet peak decoding match Python engine/infer.py & models/detector.py.
 */
(() => {
  'use strict';

  const MODEL_URL = './model/kuzushiji_det_w8_dq.onnx';
  const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

  // Exact training/inference constants from kuzushiji_det_gnn
  const LONG_SIDE = 1536;
  const PAD_DIVISOR = 32;
  const DET_STRIDE = 4;
  const DET_MAX_OBJS = 1280;
  const DET_NMS_IOU = 0.45;
  const DEFAULT_SCORE_THRESH = 0.50;
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];

  const SAMPLES = [
    {
      id: '200008316_00022_1',
      title: '通常本文（縦書き半丁）',
      bookId: '200008316',
      pageId: '00022_1',
      meta: '書籍 200008316 / 頁 00022_1（test 分割・11行・約228字）',
      src: './samples/200008316_00022_1.jpg',
    },
    {
      id: '100249537_00061_2',
      title: '料理書（余白のある半丁）',
      bookId: '100249537',
      pageId: '00061_2',
      meta: '書籍 100249537 / 頁 00061_2（test 分割・約95字）',
      src: './samples/100249537_00061_2.jpg',
    },
    {
      id: '200022050_00004_1',
      title: '複数段組（見出し・小字混在）',
      bookId: '200022050',
      pageId: '00004_1',
      meta: '書籍 200022050 / 頁 00004_1（test 分割・29セグメント・約251字）',
      src: './samples/200022050_00004_1.jpg',
    },
    {
      id: '200015843_00040_1_2',
      title: '見開き合成（高密度 26行）',
      bookId: '200015843',
      pageId: '00040_1 + 00040_2',
      meta: '書籍 200015843 / 頁 00040_1+2（test 分割・合成見開き・約671字）',
      src: './samples/200015843_00040_1_2.jpg',
    },
  ];

  // DOM elements
  const el = {
    statusDot: document.getElementById('statusDot'),
    statusText: document.getElementById('statusText'),
    sampleList: document.getElementById('sampleList'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('fileInput'),
    threshSlider: document.getElementById('threshSlider'),
    threshValue: document.getElementById('threshValue'),
    toggleBoxes: document.getElementById('toggleBoxes'),
    toggleScores: document.getElementById('toggleScores'),
    metricCount: document.getElementById('metricCount'),
    metricInferMs: document.getElementById('metricInferMs'),
    metricBackend: document.getElementById('metricBackend'),
    metricTensor: document.getElementById('metricTensor'),
    backendNote: document.getElementById('backendNote'),
    currentImageTitle: document.getElementById('currentImageTitle'),
    currentImageSource: document.getElementById('currentImageSource'),
    hoverInfo: document.getElementById('hoverInfo'),
    rerunBtn: document.getElementById('rerunBtn'),
    canvas: document.getElementById('resultCanvas'),
    overlay: document.getElementById('stageOverlay'),
    overlayTitle: document.getElementById('overlayTitle'),
    overlayDetail: document.getElementById('overlayDetail'),
    progressTrack: document.getElementById('progressTrack'),
    progressFill: document.getElementById('progressFill'),
  };

  const ctx = el.canvas.getContext('2d');

  // Application state
  const state = {
    session: null,
    sessionPromise: null,
    activeBackend: null, // 'webgpu' | 'wasm'
    fallbackReason: '',
    isRunning: false,
    selectedSampleId: SAMPLES[0].id,
    currentImage: null, // HTMLImageElement
    currentMeta: null, // { title, source }
    lastRawOutput: null, // { hmLogits, wh, off, fh, fw, newW, newH, padW, padH, origW, origH, scale, inferMs }
    currentDetections: [], // [{ x, y, w, h, score }]
    hoveredIndex: -1,
    objectUrl: null,
  };

  function setStatus(mode, text) {
    el.statusDot.className = 'status-dot';
    if (mode === 'webgpu') el.statusDot.classList.add('is-gpu');
    else if (mode === 'wasm') el.statusDot.classList.add('is-wasm');
    else if (mode === 'error') el.statusDot.classList.add('is-error');
    else el.statusDot.classList.add('is-loading');
    el.statusText.textContent = text;
  }

  function showOverlay(title, detail, progressPct = null) {
    el.overlayTitle.textContent = title;
    el.overlayDetail.textContent = detail;
    if (progressPct === null) {
      el.progressTrack.style.display = 'none';
    } else {
      el.progressTrack.style.display = 'block';
      el.progressFill.style.width = `${Math.max(0, Math.min(100, progressPct))}%`;
    }
    el.overlay.setAttribute('aria-hidden', 'false');
    el.overlay.classList.remove('is-hidden');
  }

  function hideOverlay() {
    el.overlay.setAttribute('aria-hidden', 'true');
    el.overlay.classList.add('is-hidden');
  }

  function ceilToMultiple(x, m) {
    return Math.max(m, Math.ceil(x / m) * m);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Stream-fetch ONNX model bytes with real-time progress display.
   */
  async function fetchModelWithProgress(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`モデル取得に失敗しました (HTTP ${resp.status})`);
    }
    const contentLength = Number(resp.headers.get('content-length') || 0);
    if (!resp.body || !contentLength) {
      showOverlay('ONNX モデルを読み込んでいます', 'モデルデータを展開中...', 60);
      const buf = await resp.arrayBuffer();
      return new Uint8Array(buf);
    }

    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      const pct = (received / contentLength) * 100;
      const mbDone = (received / 1e6).toFixed(1);
      const mbTotal = (contentLength / 1e6).toFixed(1);
      showOverlay('ONNX モデルをダウンロードしています', `${mbDone} MB / ${mbTotal} MB (${pct.toFixed(0)}%)`, pct);
    }

    const merged = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return merged;
  }

  /**
   * Initialize ONNX Runtime Web session:
   * 1) Try executionProviders: ['webgpu'] when navigator.gpu is available.
   * 2) Automatically fall back to ['wasm'] if WebGPU is unavailable or fails.
   */
  async function ensureSession() {
    if (state.session) return state.session;
    if (state.sessionPromise) return state.sessionPromise;

    state.sessionPromise = (async () => {
      if (typeof ort === 'undefined') {
        throw new Error('ONNX Runtime Web (ort) が読み込まれていません。ネットワーク接続を確認してください。');
      }

      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
      // GitHub Pages does not send COOP/COEP headers, so SharedArrayBuffer is unavailable there.
      ort.env.wasm.numThreads = self.crossOriginIsolated
        ? Math.min(4, navigator.hardwareConcurrency || 4)
        : 1;
      ort.env.wasm.simd = true;

      setStatus('loading', 'モデル読込中...');
      const modelBytes = await fetchModelWithProgress(MODEL_URL);

      let webgpuFailure = '';
      if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (!adapter) {
            webgpuFailure = 'GPU アダプタを取得できませんでした';
          } else {
            showOverlay('WebGPU セッションを初期化しています', 'シェーダと重みを準備中...', 100);
            const session = await ort.InferenceSession.create(modelBytes, {
              executionProviders: ['webgpu'],
              graphOptimizationLevel: 'all',
            });
            state.session = session;
            state.activeBackend = 'webgpu';
            state.fallbackReason = '';
            setStatus('webgpu', 'WebGPU 稼働中');
            el.metricBackend.textContent = 'WebGPU';
            el.backendNote.className = 'backend-note';
            el.backendNote.textContent = 'WebGPU（GPU 推論）で実行しています。';
            return session;
          }
        } catch (err) {
          webgpuFailure = err && err.message ? err.message : String(err);
          console.warn('[kuzushiji-demo] WebGPU init failed, falling back to WASM:', err);
        }
      } else {
        webgpuFailure = 'このブラウザまたは環境は WebGPU (navigator.gpu) に非対応です';
      }

      // Automatic fallback to WASM
      showOverlay(
        'WASM（CPU）セッションを初期化しています',
        'WebGPU が利用できないため WASM バックエンドへ自動切替中...',
        100
      );
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      state.session = session;
      state.activeBackend = 'wasm';
      state.fallbackReason = webgpuFailure;
      setStatus('wasm', 'WASM（CPU フォールバック）');
      el.metricBackend.textContent = 'WASM (CPU)';
      el.backendNote.className = 'backend-note is-warning';
      el.backendNote.textContent = `WebGPU を利用できないため WASM（CPU）へ自動切替しました（理由: ${webgpuFailure}）。`;
      return session;
    })();

    try {
      return await state.sessionPromise;
    } catch (err) {
      state.sessionPromise = null;
      setStatus('error', '初期化エラー');
      el.backendNote.className = 'backend-note is-error';
      el.backendNote.textContent = `モデル初期化に失敗しました: ${err.message || err}`;
      throw err;
    }
  }

  /**
   * Exact preprocessing matching engine/infer.py:
   * - Resize long side to 1536 (bilinear)
   * - Normalize to [0, 1] then ImageNet mean/std
   * - Bottom-right zero-pad to multiple of 32
   */
  function preprocessImage(img) {
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    const scale = LONG_SIDE / Math.max(origW, origH);
    const newW = Math.max(1, Math.round(origW * scale));
    const newH = Math.max(1, Math.round(origH * scale));
    const padW = ceilToMultiple(newW, PAD_DIVISOR);
    const padH = ceilToMultiple(newH, PAD_DIVISOR);

    const offscreen = document.createElement('canvas');
    offscreen.width = newW;
    offscreen.height = newH;
    const octx = offscreen.getContext('2d', { willReadFrequently: true });
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(img, 0, 0, newW, newH);
    const rgba = octx.getImageData(0, 0, newW, newH).data;

    const planeSize = padH * padW;
    const data = new Float32Array(3 * planeSize); // zero-padded bottom & right

    const inv255 = 1.0 / 255.0;
    const m0 = IMAGENET_MEAN[0], m1 = IMAGENET_MEAN[1], m2 = IMAGENET_MEAN[2];
    const s0 = 1.0 / IMAGENET_STD[0], s1 = 1.0 / IMAGENET_STD[1], s2 = 1.0 / IMAGENET_STD[2];

    for (let y = 0; y < newH; y++) {
      const rowSrc = y * newW * 4;
      const rowDst = y * padW;
      for (let x = 0; x < newW; x++) {
        const si = rowSrc + x * 4;
        const di = rowDst + x;
        data[di] = (rgba[si] * inv255 - m0) * s0;
        data[planeSize + di] = (rgba[si + 1] * inv255 - m1) * s1;
        data[2 * planeSize + di] = (rgba[si + 2] * inv255 - m2) * s2;
      }
    }

    const tensor = new ort.Tensor('float32', data, [1, 3, padH, padW]);
    return { tensor, origW, origH, newW, newH, padW, padH, scale };
  }

  /**
   * Exact CenterNet-P2 peak decoding matching models/detector.py:decode_centernet_peaks
   * + original coordinate rescaling matching engine/infer.py.
   */
  function decodeCenterNetPeaks(raw, scoreThresh) {
    const { hmLogits, wh, off, fh, fw, newW, newH, scale } = raw;
    const hw = fh * fw;

    // Pre-filter peaks above min(scoreThresh, 0.05) to match topk(max_objs=1280) >= scoreThresh identically
    const preThresh = Math.min(scoreThresh, 0.05);
    const logitPreThresh = Math.log(preThresh / (1.0 - preThresh));

    // Step 1: 3x3 max-pool local peak extraction
    const peaks = [];
    for (let y = 0; y < fh; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y + 1 < fh ? y + 1 : fh - 1;
      const rowOff = y * fw;
      for (let x = 0; x < fw; x++) {
        const idx = rowOff + x;
        const v = hmLogits[idx];
        if (v < logitPreThresh) continue;

        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x + 1 < fw ? x + 1 : fw - 1;
        let isPeak = true;
        for (let ny = y0; ny <= y1 && isPeak; ny++) {
          const nRow = ny * fw;
          for (let nx = x0; nx <= x1; nx++) {
            if (hmLogits[nRow + nx] > v) {
              isPeak = false;
              break;
            }
          }
        }
        if (isPeak) {
          const prob = 1.0 / (1.0 + Math.exp(-v));
          peaks.push({ idx, x, y, score: prob });
        }
      }
    }

    // Step 2: Top-K (DET_MAX_OBJS = 1280) descending by score
    peaks.sort((a, b) => b.score - a.score);
    const limit = Math.min(DET_MAX_OBJS, peaks.length);

    // Step 3: Filter by scoreThresh and reconstruct boxes in resized space
    const candidates = [];
    for (let i = 0; i < limit; i++) {
      const p = peaks[i];
      if (p.score < scoreThresh) break;

      const idx = p.idx;
      const predW = wh[idx] * DET_STRIDE;
      const predH = wh[hw + idx] * DET_STRIDE;
      const offX = off[idx];
      const offY = off[hw + idx];

      const cx = (p.x + offX) * DET_STRIDE;
      const cy = (p.y + offY) * DET_STRIDE;
      const bw = Math.max(2.0, predW);
      const bh = Math.max(2.0, predH);

      const x1 = clamp(cx - bw * 0.5, 0.0, newW - 1.0);
      const y1 = clamp(cy - bh * 0.5, 0.0, newH - 1.0);
      const x2 = clamp(cx + bw * 0.5, 0.0, newW);
      const y2 = clamp(cy + bh * 0.5, 0.0, newH);
      const area = Math.max(0.0, x2 - x1) * Math.max(0.0, y2 - y1);

      candidates.push({ x1, y1, x2, y2, area, score: p.score });
    }

    // Step 4: Greedy NMS (nms_iou = 0.45, matching torchvision.ops.nms)
    const suppressed = new Uint8Array(candidates.length);
    const invScale = 1.0 / scale;
    const detections = [];

    for (let i = 0; i < candidates.length; i++) {
      if (suppressed[i]) continue;
      const a = candidates[i];

      const wResized = Math.max(1.0, a.x2 - a.x1);
      const hResized = Math.max(1.0, a.y2 - a.y1);
      detections.push({
        x: a.x1 * invScale,
        y: a.y1 * invScale,
        w: wResized * invScale,
        h: hResized * invScale,
        score: a.score,
      });

      if (DET_NMS_IOU < 1.0) {
        for (let j = i + 1; j < candidates.length; j++) {
          if (suppressed[j]) continue;
          const b = candidates[j];
          const ix1 = a.x1 > b.x1 ? a.x1 : b.x1;
          const iy1 = a.y1 > b.y1 ? a.y1 : b.y1;
          const ix2 = a.x2 < b.x2 ? a.x2 : b.x2;
          const iy2 = a.y2 < b.y2 ? a.y2 : b.y2;
          const iw = ix2 - ix1;
          if (iw <= 0) continue;
          const ih = iy2 - iy1;
          if (ih <= 0) continue;
          const inter = iw * ih;
          const union = a.area + b.area - inter;
          if (union > 0 && inter / union > DET_NMS_IOU) {
            suppressed[j] = 1;
          }
        }
      }
    }

    return detections;
  }

  /**
   * Draw current image and detected character boxes onto the canvas.
   */
  function renderCanvas() {
    const img = state.currentImage;
    if (!img) return;

    const w = img.naturalWidth;
    const h = img.naturalHeight;
    if (el.canvas.width !== w || el.canvas.height !== h) {
      el.canvas.width = w;
      el.canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    if (!el.toggleBoxes.checked) return;

    const dets = state.currentDetections;
    const showScores = el.toggleScores.checked;
    const baseLine = Math.max(1.5, Math.min(3.0, Math.max(w, h) / 760));

    ctx.save();
    for (let i = 0; i < dets.length; i++) {
      const b = dets[i];
      const isHovered = i === state.hoveredIndex;

      ctx.fillStyle = isHovered ? 'rgba(198, 59, 43, 0.24)' : 'rgba(198, 59, 43, 0.08)';
      ctx.fillRect(b.x, b.y, b.w, b.h);

      ctx.strokeStyle = isHovered ? '#ffdf4d' : '#d93829';
      ctx.lineWidth = isHovered ? baseLine * 1.9 : baseLine;
      ctx.strokeRect(b.x, b.y, b.w, b.h);

      if (showScores) {
        const label = b.score.toFixed(2);
        const fontSize = Math.max(10, Math.round(Math.max(w, h) / 115));
        ctx.font = `600 ${fontSize}px Inter, sans-serif`;
        const tw = ctx.measureText(label).width;
        const lh = fontSize + 4;
        const lx = b.x;
        const ly = b.y >= lh ? b.y - lh : b.y;
        ctx.fillStyle = 'rgba(20, 23, 28, 0.82)';
        ctx.fillRect(lx, ly, tw + 6, lh);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, lx + 3, ly + fontSize);
      }
    }
    ctx.restore();
  }

  function applyThresholdAndRender() {
    if (!state.lastRawOutput) return;
    const thresh = parseFloat(el.threshSlider.value);
    state.currentDetections = decodeCenterNetPeaks(state.lastRawOutput, thresh);
    state.hoveredIndex = -1;
    el.metricCount.textContent = `${state.currentDetections.length.toLocaleString('ja-JP')} 字`;
    el.hoverInfo.textContent = 'ボックスにカーソルを合わせるとスコアを表示します';
    renderCanvas();
  }

  async function runInferenceOnCurrentImage() {
    if (!state.currentImage || state.isRunning) return;
    state.isRunning = true;
    el.rerunBtn.disabled = true;

    try {
      const session = await ensureSession();
      const backendLabel = state.activeBackend === 'webgpu' ? 'WebGPU' : 'WASM (CPU)';
      showOverlay(
        `文字検出を実行しています（${backendLabel}）`,
        state.activeBackend === 'wasm'
          ? 'CPU 推論のため数秒〜十数秒かかる場合があります'
          : 'GPU 上で推論を実行中...'
      );

      // Yield cleanly (using setTimeout rather than rAF so background tabs never stall)
      await new Promise((resolve) => setTimeout(resolve, 32));

      const tPre0 = performance.now();
      const prep = preprocessImage(state.currentImage);
      const tPreMs = performance.now() - tPre0;

      el.metricTensor.textContent = `${prep.padW}×${prep.padH}`;

      const tRun0 = performance.now();
      const outputs = await session.run({ images: prep.tensor });
      const inferMs = performance.now() - tRun0;

      // Copy typed arrays out before releasing GPU/WASM tensors
      const hmTensor = outputs.hm_logits;
      const whTensor = outputs.wh;
      const offTensor = outputs.off;

      const hmData = new Float32Array(await hmTensor.getData());
      const whData = new Float32Array(await whTensor.getData());
      const offData = new Float32Array(await offTensor.getData());

      const fh = hmTensor.dims[2];
      const fw = hmTensor.dims[3];

      if (typeof prep.tensor.dispose === 'function') prep.tensor.dispose();
      if (typeof hmTensor.dispose === 'function') hmTensor.dispose();
      if (typeof whTensor.dispose === 'function') whTensor.dispose();
      if (typeof offTensor.dispose === 'function') offTensor.dispose();

      state.lastRawOutput = {
        hmLogits: hmData,
        wh: whData,
        off: offData,
        fh,
        fw,
        newW: prep.newW,
        newH: prep.newH,
        padW: prep.padW,
        padH: prep.padH,
        origW: prep.origW,
        origH: prep.origH,
        scale: prep.scale,
        inferMs,
        preprocessMs: tPreMs,
      };

      const tPost0 = performance.now();
      applyThresholdAndRender();
      const postMs = performance.now() - tPost0;

      el.metricInferMs.textContent = `${Math.round(inferMs).toLocaleString('ja-JP')} ms`;
      el.metricInferMs.title = `前処理 ${Math.round(tPreMs)} ms / モデル推論 ${Math.round(inferMs)} ms / 後処理 ${Math.round(postMs)} ms`;

      // Expose structured telemetry for verification/inspection
      window.__KUZUSHIJI_DEMO_STATE__ = {
        backend: state.activeBackend,
        fallbackReason: state.fallbackReason,
        imageTitle: state.currentMeta?.title || '',
        imageSource: state.currentMeta?.source || '',
        origSize: [prep.origW, prep.origH],
        tensorShape: [1, 3, prep.padH, prep.padW],
        threshold: parseFloat(el.threshSlider.value),
        detectionsCount: state.currentDetections.length,
        inferMs: Math.round(inferMs * 10) / 10,
        preprocessMs: Math.round(tPreMs * 10) / 10,
        postprocessMs: Math.round(postMs * 10) / 10,
        sampleBoxes: state.currentDetections.slice(0, 5),
      };

      hideOverlay();
    } catch (err) {
      console.error('[kuzushiji-demo] Inference failed:', err);
      showOverlay('推論エラーが発生しました', err.message || String(err));
      setStatus('error', '推論エラー');
    } finally {
      state.isRunning = false;
      el.rerunBtn.disabled = false;
    }
  }

  function loadImageFromUrl(src, meta) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        state.currentImage = img;
        state.currentMeta = meta;
        state.lastRawOutput = null;
        state.currentDetections = [];
        state.hoveredIndex = -1;
        el.currentImageTitle.textContent = meta.title;
        el.currentImageSource.textContent = `${meta.source}（${img.naturalWidth}×${img.naturalHeight}px）`;
        renderCanvas();
        resolve(img);
      };
      img.onerror = () => reject(new Error(`画像の読み込みに失敗しました: ${src}`));
      img.src = src;
    });
  }

  async function selectSample(sample) {
    state.selectedSampleId = sample.id;
    updateSampleRadioUI();
    try {
      await loadImageFromUrl(sample.src, {
        title: sample.title,
        source: sample.meta,
      });
      await runInferenceOnCurrentImage();
    } catch (err) {
      showOverlay('画像読込エラー', err.message || String(err));
    }
  }

  async function handleUserFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      showOverlay('未対応のファイル形式です', 'JPEG・PNG・WebP などの画像ファイルを選択してください。');
      return;
    }
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
    }
    state.objectUrl = URL.createObjectURL(file);
    state.selectedSampleId = null;
    updateSampleRadioUI();
    try {
      await loadImageFromUrl(state.objectUrl, {
        title: file.name,
        source: `ローカル画像（${(file.size / 1024).toFixed(1)} KB）`,
      });
      await runInferenceOnCurrentImage();
    } catch (err) {
      showOverlay('画像読込エラー', err.message || String(err));
    }
  }

  function updateSampleRadioUI() {
    const buttons = el.sampleList.querySelectorAll('.sample-option');
    buttons.forEach((btn) => {
      const active = btn.dataset.sampleId === state.selectedSampleId;
      btn.setAttribute('aria-checked', active ? 'true' : 'false');
    });
  }

  function buildSampleList() {
    el.sampleList.innerHTML = '';
    for (const s of SAMPLES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-option';
      btn.role = 'radio';
      btn.dataset.sampleId = s.id;
      btn.setAttribute('aria-checked', s.id === state.selectedSampleId ? 'true' : 'false');

      const thumb = document.createElement('img');
      thumb.className = 'sample-thumb';
      thumb.src = s.src;
      thumb.alt = `${s.title}（${s.bookId} ${s.pageId}）`;
      thumb.loading = 'lazy';

      const info = document.createElement('span');
      info.className = 'sample-info';

      const name = document.createElement('span');
      name.className = 'sample-name';
      name.textContent = s.title;

      const meta = document.createElement('span');
      meta.className = 'sample-meta';
      meta.textContent = `${s.bookId} / ${s.pageId}`;

      info.appendChild(name);
      info.appendChild(meta);
      btn.appendChild(thumb);
      btn.appendChild(info);

      btn.addEventListener('click', () => {
        if (!state.isRunning) {
          selectSample(s);
        }
      });
      el.sampleList.appendChild(btn);
    }
  }

  function bindEvents() {
    el.threshSlider.value = DEFAULT_SCORE_THRESH.toFixed(2);
    el.threshValue.textContent = DEFAULT_SCORE_THRESH.toFixed(2);

    el.threshSlider.addEventListener('input', () => {
      const v = parseFloat(el.threshSlider.value);
      el.threshValue.textContent = v.toFixed(2);
      applyThresholdAndRender();
      if (window.__KUZUSHIJI_DEMO_STATE__) {
        window.__KUZUSHIJI_DEMO_STATE__.threshold = v;
        window.__KUZUSHIJI_DEMO_STATE__.detectionsCount = state.currentDetections.length;
      }
    });

    el.toggleBoxes.addEventListener('change', renderCanvas);
    el.toggleScores.addEventListener('change', renderCanvas);
    el.rerunBtn.addEventListener('click', () => runInferenceOnCurrentImage());

    // Dropzone click & keyboard
    el.dropzone.addEventListener('click', () => el.fileInput.click());
    el.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        el.fileInput.click();
      }
    });
    el.fileInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleUserFile(file);
      el.fileInput.value = '';
    });

    // Drag and drop
    ['dragenter', 'dragover'].forEach((ev) => {
      el.dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach((ev) => {
      el.dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        el.dropzone.classList.remove('is-dragover');
      });
    });
    el.dropzone.addEventListener('drop', (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleUserFile(file);
    });

    // Hover inspection on canvas
    el.canvas.addEventListener('mousemove', (e) => {
      if (!state.currentDetections.length || !el.toggleBoxes.checked) return;
      const rect = el.canvas.getBoundingClientRect();
      const scaleX = el.canvas.width / rect.width;
      const scaleY = el.canvas.height / rect.height;
      const mx = (e.clientX - rect.left) * scaleX;
      const my = (e.clientY - rect.top) * scaleY;

      let hit = -1;
      for (let i = 0; i < state.currentDetections.length; i++) {
        const b = state.currentDetections[i];
        if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
          hit = i;
          break;
        }
      }
      if (hit !== state.hoveredIndex) {
        state.hoveredIndex = hit;
        if (hit >= 0) {
          const b = state.currentDetections[hit];
          el.hoverInfo.textContent = `スコア ${b.score.toFixed(3)} ｜ 位置 (${Math.round(b.x)}, ${Math.round(b.y)}) サイズ ${Math.round(b.w)}×${Math.round(b.h)} px`;
        } else {
          el.hoverInfo.textContent = 'ボックスにカーソルを合わせるとスコアを表示します';
        }
        renderCanvas();
      }
    });

    el.canvas.addEventListener('mouseleave', () => {
      if (state.hoveredIndex !== -1) {
        state.hoveredIndex = -1;
        el.hoverInfo.textContent = 'ボックスにカーソルを合わせるとスコアを表示します';
        renderCanvas();
      }
    });
  }

  // Bootstrap
  buildSampleList();
  bindEvents();
  selectSample(SAMPLES[0]);
})();
