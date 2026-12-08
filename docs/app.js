/**
 * kuzushiji-det-gnn Browser Character Detection + 2-Tier GNN Reading-Order Demo
 *
 * Pipeline:
 *   Stage 1 (ONNX w8_dq): ConvNeXt-Small + FPN P2 + CenterNet-P2 -> hm_logits, wh, off, feat (P2)
 *   JS Glue:              CenterNet peak decode & NMS (at MIN_SLIDER_THRESH=0.10), exact RoIAlign (3x3),
 *                         immediate P2 release, k-NN (k=12) graph construction
 *   Stage 2 (ONNX FP32):  roi_extractor.proj + 3-layer 4-head Char GATv2 -> char_h, next_logits
 *   JS Glue:              decode_char_chains + column geometric features
 *   Stage 3 (ONNX FP32):  ColumnPooling + 2-layer 4-head Column Graph Transformer -> col_trans_logits, col_order_a
 *   JS Glue:              BigInt beam search (beam_width=8) -> full page reading order
 *
 * Inference: ONNX Runtime Web — per-session WebGPU primary, automatic WASM fallback.
 * Graceful degradation: if reading-order sessions fail, detection-only boxes remain fully functional.
 */
(() => {
  'use strict';

  const MODEL_URLS = {
    det: './model/kuzushiji_det_w8_dq.onnx',
    charGnn: './model/kuzushiji_char_gnn.onnx',
    colTf: './model/kuzushiji_col_tf.onnx',
  };
  const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

  // Exact training/inference constants from kuzushiji_det_gnn
  const LONG_SIDE = 1536;
  const PAD_DIVISOR = 32;
  const DET_STRIDE = 4;
  const DET_MAX_OBJS = 1280;
  const DET_NMS_IOU = 0.45;
  const DEFAULT_SCORE_THRESH = 0.50;
  const MIN_SLIDER_THRESH = 0.10;
  const KNN_K = 12;
  const MIN_LINK_PROB = 0.25;
  const BEAM_WIDTH = 8;
  const PAIR_WEIGHT = 0.25;
  const ROI_DIM = 256 * 3 * 3;
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];

  // Distinct, high-contrast column ink palette (cycles per column)
  const COL_PALETTE = [
    { stroke: '#d93829', fill: 'rgba(217, 56, 41, 0.09)', badge: '#b42318', line: 'rgba(217, 56, 41, 0.52)' },
    { stroke: '#1d63b8', fill: 'rgba(29, 99, 184, 0.09)', badge: '#164c8f', line: 'rgba(29, 99, 184, 0.52)' },
    { stroke: '#147d58', fill: 'rgba(20, 125, 88, 0.09)', badge: '#0f6144', line: 'rgba(20, 125, 88, 0.52)' },
    { stroke: '#9a5b13', fill: 'rgba(154, 91, 19, 0.09)', badge: '#7c470d', line: 'rgba(154, 91, 19, 0.52)' },
    { stroke: '#7b3fa0', fill: 'rgba(123, 63, 160, 0.09)', badge: '#602e7f', line: 'rgba(123, 63, 160, 0.52)' },
    { stroke: '#0e7490', fill: 'rgba(14, 116, 144, 0.09)', badge: '#0b5b71', line: 'rgba(14, 116, 144, 0.52)' },
  ];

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

  const RO = window.KuzushijiReadingOrder;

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
    toggleOrder: document.getElementById('toggleOrder'),
    togglePath: document.getElementById('togglePath'),
    toggleScores: document.getElementById('toggleScores'),
    metricCount: document.getElementById('metricCount'),
    metricInferMs: document.getElementById('metricInferMs'),
    metricBackend: document.getElementById('metricBackend'),
    metricTensor: document.getElementById('metricTensor'),
    backendNote: document.getElementById('backendNote'),
    currentImageTitle: document.getElementById('currentImageTitle'),
    currentImageSource: document.getElementById('currentImageSource'),
    hoverInfo: document.getElementById('hoverInfo'),
    timingBreakdown: document.getElementById('timingBreakdown'),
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
    sessions: { det: null, charGnn: null, colTf: null },
    modelBytes: { charGnn: null, colTf: null }, // kept only while needed for runtime WebGPU->WASM retry
    backends: { det: null, charGnn: null, colTf: null },
    fallbackReasons: { det: '', charGnn: '', colTf: '' },
    initPromise: null,
    readingOrderAvailable: false,
    readingOrderError: '',
    isRunning: false,
    roRunning: false,
    pendingRoThresh: null,
    imageGeneration: 0,
    selectedSampleId: SAMPLES[0].id,
    currentImage: null,
    currentMeta: null,
    // Cached per-image post-Stage1 result (P2 feat already disposed after extracting allRoiPooled)
    cachedPage: null, // { allCandidates, allRoiPooled, newW, newH, padW, padH, origW, origH, scale, detInferMs, preprocessMs, roiAllMs }
    currentDetections: [], // ordered when reading order succeeds: [{ x, y, w, h, rx, ry, rw, rh, score, order, col, posInCol, colSize }]
    currentColumns: [], // number[][] (0-based indices into currentDetections)
    lastRoTiming: null,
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

  function updateBackendReadout() {
    const bDet = state.backends.det;
    const bChar = state.backends.charGnn;
    const bCol = state.backends.colTf;
    const allWebGpu = bDet === 'webgpu' && (!state.readingOrderAvailable || (bChar === 'webgpu' && bCol === 'webgpu'));
    const anyWebGpu = bDet === 'webgpu' || bChar === 'webgpu' || bCol === 'webgpu';

    if (!state.readingOrderAvailable && state.readingOrderError) {
      setStatus(bDet === 'webgpu' ? 'webgpu' : 'wasm', `${bDet === 'webgpu' ? 'WebGPU' : 'WASM'}（検出のみ）`);
      el.metricBackend.textContent = bDet === 'webgpu' ? 'WebGPU' : 'WASM (CPU)';
      el.backendNote.className = 'backend-note is-warning';
      el.backendNote.textContent = `読み順モデルの初期化に失敗したため検出のみモードで動作しています（${state.readingOrderError}）。`;
      return;
    }

    if (allWebGpu) {
      setStatus('webgpu', 'WebGPU 稼働中（全段）');
      el.metricBackend.textContent = 'WebGPU';
      el.backendNote.className = 'backend-note';
      el.backendNote.textContent = '検出・文字 GNN・列 Transformer の全段を WebGPU（GPU 推論）で実行しています。';
    } else if (anyWebGpu) {
      setStatus('webgpu', 'WebGPU + WASM 併用');
      el.metricBackend.textContent = 'WebGPU + WASM';
      el.backendNote.className = 'backend-note is-warning';
      const detail = `検出: ${bDet || '-'} / 文字GNN: ${bChar || '-'} / 列TF: ${bCol || '-'}`;
      const reason = state.fallbackReasons.charGnn || state.fallbackReasons.colTf || state.fallbackReasons.det;
      el.backendNote.textContent = `一部ステージを WASM へ自動切替しました（${detail}${reason ? `・理由: ${reason}` : ''}）。`;
    } else {
      setStatus('wasm', 'WASM（CPU フォールバック）');
      el.metricBackend.textContent = 'WASM (CPU)';
      el.backendNote.className = 'backend-note is-warning';
      const reason = state.fallbackReasons.det || state.fallbackReasons.charGnn || state.fallbackReasons.colTf;
      el.backendNote.textContent = `WebGPU を利用できないため全段を WASM（CPU）へ自動切替しました（理由: ${reason}）。`;
    }
  }

  /**
   * Stream-fetch a binary model with weighted overall progress reporting.
   */
  async function fetchModelWithProgress(url, label, basePct, spanPct) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`${label} の取得に失敗しました (HTTP ${resp.status})`);
    }
    const contentLength = Number(resp.headers.get('content-length') || 0);
    if (!resp.body || !contentLength) {
      showOverlay(`${label} を読み込んでいます`, 'モデルデータを展開中...', basePct + spanPct * 0.5);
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
      const frac = Math.min(1, received / contentLength);
      const pct = basePct + frac * spanPct;
      const mbDone = (received / 1e6).toFixed(1);
      const mbTotal = (contentLength / 1e6).toFixed(1);
      showOverlay(`${label} をダウンロードしています`, `${mbDone} MB / ${mbTotal} MB (${Math.round(pct)}%)`, pct);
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
   * Create a single ONNX Runtime Web session with WebGPU-first + automatic WASM fallback.
   */
  async function createSessionWithFallback(bytes, key, label, hasWebGpuAdapter, webGpuPreFail) {
    let webgpuFailure = webGpuPreFail;
    if (hasWebGpuAdapter) {
      try {
        showOverlay(`${label} を WebGPU で初期化しています`, 'シェーダと重みを準備中...', 96);
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        state.backends[key] = 'webgpu';
        state.fallbackReasons[key] = '';
        return session;
      } catch (err) {
        webgpuFailure = err && err.message ? err.message : String(err);
        console.warn(`[kuzushiji-demo] WebGPU init failed for ${key}, falling back to WASM:`, err);
      }
    }

    showOverlay(
      `${label} を WASM（CPU）で初期化しています`,
      'WebGPU 非対応のため WASM バックエンドへ自動切替中...',
      98
    );
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.backends[key] = 'wasm';
    state.fallbackReasons[key] = webgpuFailure;
    return session;
  }

  /**
   * Initialize all 3 ONNX sessions (Stage 1 mandatory; Stage 2 & 3 degrade gracefully on error).
   */
  async function ensureSessions() {
    if (state.sessions.det) return state.sessions;
    if (state.initPromise) return state.initPromise;

    state.initPromise = (async () => {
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

      // Probe WebGPU adapter once
      let hasWebGpuAdapter = false;
      let webGpuPreFail = '';
      if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            hasWebGpuAdapter = true;
          } else {
            webGpuPreFail = 'GPU アダプタを取得できませんでした';
          }
        } catch (err) {
          webGpuPreFail = err && err.message ? err.message : String(err);
        }
      } else {
        webGpuPreFail = 'このブラウザまたは環境は WebGPU (navigator.gpu) に非対応です';
      }

      // 1. Stage 1 Detector (+ P2) — mandatory
      const detBytes = await fetchModelWithProgress(MODEL_URLS.det, '検出モデル（Stage 1）', 0, 76);
      state.sessions.det = await createSessionWithFallback(
        detBytes,
        'det',
        '検出モデル（Stage 1）',
        hasWebGpuAdapter,
        webGpuPreFail
      );

      // 2. Stage 2 Char GNN & Stage 3 Col Transformer — graceful degradation if unavailable
      if (!RO) {
        state.readingOrderAvailable = false;
        state.readingOrderError = 'reading_order.js が読み込まれていません';
      } else {
        try {
          const charBytes = await fetchModelWithProgress(MODEL_URLS.charGnn, '文字 GNN（Stage 2）', 76, 12);
          const colBytes = await fetchModelWithProgress(MODEL_URLS.colTf, '列 Transformer（Stage 3）', 88, 8);
          state.sessions.charGnn = await createSessionWithFallback(
            charBytes,
            'charGnn',
            '文字 GNN（Stage 2）',
            hasWebGpuAdapter,
            webGpuPreFail
          );
          state.sessions.colTf = await createSessionWithFallback(
            colBytes,
            'colTf',
            '列 Transformer（Stage 3）',
            hasWebGpuAdapter,
            webGpuPreFail
          );
          // Retain bytes only if running on WebGPU (for runtime fallback retry); release on WASM
          state.modelBytes.charGnn = state.backends.charGnn === 'webgpu' ? charBytes : null;
          state.modelBytes.colTf = state.backends.colTf === 'webgpu' ? colBytes : null;
          state.readingOrderAvailable = true;
          state.readingOrderError = '';
        } catch (err) {
          console.warn('[kuzushiji-demo] Reading-order session init failed; continuing detection-only:', err);
          state.readingOrderAvailable = false;
          state.readingOrderError = err && err.message ? err.message : String(err);
        }
      }

      updateBackendReadout();
      return state.sessions;
    })();

    try {
      return await state.initPromise;
    } catch (err) {
      state.initPromise = null;
      setStatus('error', '初期化エラー');
      el.backendNote.className = 'backend-note is-error';
      el.backendNote.textContent = `モデル初期化に失敗しました: ${err.message || err}`;
      throw err;
    }
  }

  /**
   * Run a reading-order ONNX session, with automatic single-retry WASM fallback if WebGPU fails at run() time.
   */
  async function runReadingOrderSession(key, feeds) {
    try {
      return await state.sessions[key].run(feeds);
    } catch (err) {
      if (state.backends[key] === 'webgpu' && state.modelBytes[key]) {
        const msg = err && err.message ? err.message : String(err);
        console.warn(`[kuzushiji-demo] WebGPU run() failed for ${key}, retrying on WASM:`, err);
        const wasmSess = await ort.InferenceSession.create(state.modelBytes[key], {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        state.sessions[key] = wasmSess;
        state.backends[key] = 'wasm';
        state.fallbackReasons[key] = `WebGPU 推論時エラー: ${msg}`;
        state.modelBytes[key] = null;
        updateBackendReadout();
        return await wasmSess.run(feeds);
      }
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
   * Exact CenterNet-P2 peak decoding matching models/detector.py:decode_centernet_peaks.
   * Returns boxes carrying BOTH resized-space (rx, ry, rw, rh) for reading-order GNN
   * and original-space (x, y, w, h) for canvas display.
   *
   * Because score-descending greedy NMS has the exact prefix property (lower-score boxes
   * never suppress higher-score boxes), decoding once at MIN_SLIDER_THRESH=0.10 produces
   * a superset whose prefix (score >= thresh) is identical to running NMS at `thresh`.
   */
  function decodeCenterNetPeaks(hmLogits, wh, off, fh, fw, newW, newH, scale, scoreThresh) {
    const hw = fh * fw;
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

    // Step 2: Top-K (DET_MAX_OBJS = 1280) descending by score with deterministic tie-break
    peaks.sort((a, b) => (b.score - a.score) || (a.idx - b.idx));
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

      const rw = Math.max(1.0, a.x2 - a.x1);
      const rh = Math.max(1.0, a.y2 - a.y1);
      detections.push({
        // Original image space (for Canvas display)
        x: a.x1 * invScale,
        y: a.y1 * invScale,
        w: rw * invScale,
        h: rh * invScale,
        // Resized pre-padding space (for RoIAlign & GNN)
        rx: a.x1,
        ry: a.y1,
        rw,
        rh,
        score: a.score,
        order: null,
        col: null,
        posInCol: null,
        colSize: null,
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
   * Run Stage 2 (Char GNN) + Stage 3 (Col Transformer) + JS graph/chain/beam on a thresholded prefix.
   */
  async function executeReadingOrder(activeBoxes, activeRoiSlice, newW, newH) {
    const n = activeBoxes.length;
    const breakdown = { knnMs: 0, charGnnMs: 0, chainsMs: 0, colInMs: 0, colTfMs: 0, beamMs: 0, totalMs: 0 };
    const tTotal0 = performance.now();

    if (n === 0) {
      return { orderedDetections: [], columns: [], breakdown };
    }
    if (n === 1) {
      const only = { ...activeBoxes[0], order: 1, col: 1, posInCol: 1, colSize: 1 };
      return { orderedDetections: [only], columns: [[0]], breakdown };
    }

    // 1. JS k-NN graph & character geometric features
    const tKnn0 = performance.now();
    const graph = RO.buildCharGraphAndGeo(activeBoxes, newW, newH, KNN_K);
    breakdown.knnMs = performance.now() - tKnn0;

    // 2. Stage 2: Char GNN ONNX
    const tChar0 = performance.now();
    const roiCopy = new Float32Array(activeRoiSlice); // standalone buffer for ort.Tensor
    const tRoi = new ort.Tensor('float32', roiCopy, [n, ROI_DIM]);
    const tNodeGeo = new ort.Tensor('float32', graph.nodeGeo, [n, 67]);
    const tKnnIdx = new ort.Tensor('int32', graph.knnIdx, [n, KNN_K]);
    const tKnnValid = new ort.Tensor('float32', graph.knnValidF, [n, KNN_K]);
    const tEdgeAttr = new ort.Tensor('float32', graph.edgeAttr, [n, KNN_K, 10]);

    let charHData;
    let nextLogitsData;
    let charOut = null;
    try {
      charOut = await runReadingOrderSession('charGnn', {
        roi_pooled: tRoi,
        node_geo: tNodeGeo,
        knn_idx: tKnnIdx,
        knn_valid_f: tKnnValid,
        edge_attr: tEdgeAttr,
      });
      charHData = new Float32Array(await charOut.char_h.getData());
      nextLogitsData = new Float32Array(await charOut.next_logits.getData());
    } finally {
      if (typeof tRoi.dispose === 'function') tRoi.dispose();
      if (typeof tNodeGeo.dispose === 'function') tNodeGeo.dispose();
      if (typeof tKnnIdx.dispose === 'function') tKnnIdx.dispose();
      if (typeof tKnnValid.dispose === 'function') tKnnValid.dispose();
      if (typeof tEdgeAttr.dispose === 'function') tEdgeAttr.dispose();
      if (charOut) {
        if (charOut.char_h && typeof charOut.char_h.dispose === 'function') charOut.char_h.dispose();
        if (charOut.next_logits && typeof charOut.next_logits.dispose === 'function') charOut.next_logits.dispose();
      }
    }
    breakdown.charGnnMs = performance.now() - tChar0;

    // 3. JS Character chain decoding
    const tCh0 = performance.now();
    const chains = RO.decodeCharChains(nextLogitsData, graph.knnIdx, graph.knnValidF, n, KNN_K, MIN_LINK_PROB);
    breakdown.chainsMs = performance.now() - tCh0;

    const m = chains.length;
    let colOrder;
    if (m <= 1) {
      colOrder = m === 1 ? [0] : [];
    } else {
      // 4. JS Column geometric inputs
      const tCi0 = performance.now();
      const ci = RO.buildColumnInputs(chains, activeBoxes, newW, newH);
      breakdown.colInMs = performance.now() - tCi0;

      // 5. Stage 3: Column Pooling + Column Transformer ONNX
      const tCol0 = performance.now();
      const tCharH = new ort.Tensor('float32', charHData, [n, 256]);
      const tMemberMask = new ort.Tensor('float32', ci.memberMaskF, [m, n]);
      const tColStart = new ort.Tensor('int32', ci.colStartIdx, [m]);
      const tColEnd = new ort.Tensor('int32', ci.colEndIdx, [m]);
      const tColGeo = new ort.Tensor('float32', ci.colGeo, [m, 67]);
      const tPairFeat = new ort.Tensor('float32', ci.pairFeat, [m, m, 8]);
      const tTransMask = new ort.Tensor('float32', ci.transKeepMask, [m + 1, m + 1]);

      let colTransData;
      let colOrderAData;
      let colOut = null;
      try {
        colOut = await runReadingOrderSession('colTf', {
          char_h: tCharH,
          member_mask_f: tMemberMask,
          col_start_idx: tColStart,
          col_end_idx: tColEnd,
          col_geo: tColGeo,
          pair_feat: tPairFeat,
          trans_keep_mask: tTransMask,
        });
        colTransData = new Float32Array(await colOut.col_trans_logits.getData());
        colOrderAData = new Float32Array(await colOut.col_order_a.getData());
      } finally {
        if (typeof tCharH.dispose === 'function') tCharH.dispose();
        if (typeof tMemberMask.dispose === 'function') tMemberMask.dispose();
        if (typeof tColStart.dispose === 'function') tColStart.dispose();
        if (typeof tColEnd.dispose === 'function') tColEnd.dispose();
        if (typeof tColGeo.dispose === 'function') tColGeo.dispose();
        if (typeof tPairFeat.dispose === 'function') tPairFeat.dispose();
        if (typeof tTransMask.dispose === 'function') tTransMask.dispose();
        if (colOut) {
          if (colOut.col_trans_logits && typeof colOut.col_trans_logits.dispose === 'function') {
            colOut.col_trans_logits.dispose();
          }
          if (colOut.col_order_a && typeof colOut.col_order_a.dispose === 'function') {
            colOut.col_order_a.dispose();
          }
        }
      }
      breakdown.colTfMs = performance.now() - tCol0;

      // 6. JS BigInt Beam Search
      const tBeam0 = performance.now();
      colOrder = RO.decodeColumnOrderBeam(colTransData, colOrderAData, m, BEAM_WIDTH, PAIR_WEIGHT);
      breakdown.beamMs = performance.now() - tBeam0;
    }

    // 7. Assemble final reading-order list
    const orderedDetections = [];
    const orderedColumns = [];
    let cursor = 0;
    for (let ci = 0; ci < colOrder.length; ci++) {
      const ch = chains[colOrder[ci]];
      const colIndices = [];
      for (let pos = 0; pos < ch.length; pos++) {
        const origIdx = ch[pos];
        orderedDetections.push({
          ...activeBoxes[origIdx],
          order: cursor + 1,
          col: ci + 1,
          posInCol: pos + 1,
          colSize: ch.length,
        });
        colIndices.push(cursor);
        cursor++;
      }
      orderedColumns.push(colIndices);
    }

    breakdown.totalMs = performance.now() - tTotal0;
    return { orderedDetections, columns: orderedColumns, breakdown };
  }

  /**
   * Draw current image, reading-order flow lines, detected character boxes, and reading-order numbers.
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

    const dets = state.currentDetections;
    const cols = state.currentColumns;
    if (!dets.length) return;

    const showBoxes = el.toggleBoxes.checked;
    const showOrder = el.toggleOrder.checked;
    const showPath = el.togglePath.checked;
    const showScores = el.toggleScores.checked;
    const hasOrder = cols.length > 0 && dets[0].order !== null;
    const baseLine = Math.max(1.5, Math.min(3.0, Math.max(w, h) / 760));
    const hoveredCol = state.hoveredIndex >= 0 && dets[state.hoveredIndex] ? dets[state.hoveredIndex].col : null;

    ctx.save();

    // 1. Reading-order path lines (drawn underneath boxes/badges so text remains legible)
    if (showPath && hasOrder) {
      // Inter-column subtle dashed jump lines
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = Math.max(1.2, baseLine * 0.75);
      ctx.strokeStyle = 'rgba(20, 23, 28, 0.34)';
      for (let c = 0; c < cols.length - 1; c++) {
        const curCol = cols[c];
        const nextCol = cols[c + 1];
        if (!curCol.length || !nextCol.length) continue;
        const a = dets[curCol[curCol.length - 1]];
        const b = dets[nextCol[0]];
        ctx.beginPath();
        ctx.moveTo(a.x + a.w * 0.5, a.y + a.h * 0.5);
        ctx.lineTo(b.x + b.w * 0.5, b.y + b.h * 0.5);
        ctx.stroke();
      }
      ctx.restore();

      // Intra-column solid flow lines (color-coded by column)
      for (let c = 0; c < cols.length; c++) {
        const colIndices = cols[c];
        if (colIndices.length < 2) continue;
        const pal = COL_PALETTE[c % COL_PALETTE.length];
        const isColHovered = hoveredCol !== null && hoveredCol === c + 1;
        ctx.beginPath();
        for (let k = 0; k < colIndices.length; k++) {
          const b = dets[colIndices[k]];
          const cx = b.x + b.w * 0.5;
          const cy = b.y + b.h * 0.5;
          if (k === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        }
        ctx.strokeStyle = isColHovered ? pal.stroke : pal.line;
        ctx.lineWidth = isColHovered ? baseLine * 2.1 : baseLine * 1.15;
        ctx.stroke();
      }
    }

    // 2. Character bounding boxes
    if (showBoxes) {
      for (let i = 0; i < dets.length; i++) {
        const b = dets[i];
        const isHovered = i === state.hoveredIndex;
        const isColHovered = hoveredCol !== null && b.col === hoveredCol;
        const pal = hasOrder && b.col !== null
          ? COL_PALETTE[(b.col - 1) % COL_PALETTE.length]
          : COL_PALETTE[0];

        ctx.fillStyle = isHovered
          ? 'rgba(255, 223, 77, 0.30)'
          : isColHovered
            ? 'rgba(255, 223, 77, 0.14)'
            : pal.fill;
        ctx.fillRect(b.x, b.y, b.w, b.h);

        ctx.strokeStyle = isHovered ? '#ffdf4d' : pal.stroke;
        ctx.lineWidth = isHovered ? baseLine * 2.1 : isColHovered ? baseLine * 1.45 : baseLine;
        ctx.strokeRect(b.x, b.y, b.w, b.h);
      }
    }

    // 3. Reading-order badges & optional scores (drawn on top of all boxes)
    if ((showOrder && hasOrder) || showScores) {
      const scoreFont = Math.max(10, Math.round(Math.max(w, h) / 118));
      for (let i = 0; i < dets.length; i++) {
        const b = dets[i];
        const isHovered = i === state.hoveredIndex;
        const pal = hasOrder && b.col !== null
          ? COL_PALETTE[(b.col - 1) % COL_PALETTE.length]
          : COL_PALETTE[0];

        if (showOrder && hasOrder && b.order !== null) {
          const label = String(b.order);
          const fontSize = Math.round(clamp(Math.min(b.w, b.h) * 0.34, 9, 15));
          ctx.font = `700 ${fontSize}px Inter, sans-serif`;
          const tw = ctx.measureText(label).width;
          const padX = Math.max(3, Math.round(fontSize * 0.28));
          const pillW = tw + padX * 2;
          const pillH = fontSize + 3;
          // Anchor at top-right of each character box (natural for vertical Japanese reading)
          const px = clamp(b.x + b.w - pillW, 0, Math.max(0, w - pillW));
          const py = clamp(b.y, 0, Math.max(0, h - pillH));

          ctx.fillStyle = isHovered ? '#14171c' : pal.badge;
          ctx.fillRect(px, py, pillW, pillH);
          ctx.fillStyle = isHovered ? '#ffdf4d' : '#ffffff';
          ctx.textBaseline = 'top';
          ctx.fillText(label, px + padX, py + 1.5);
        }

        if (showScores) {
          const sLabel = b.score.toFixed(2);
          ctx.font = `600 ${scoreFont}px Inter, sans-serif`;
          const tw = ctx.measureText(sLabel).width;
          const lh = scoreFont + 3;
          const lx = clamp(b.x, 0, Math.max(0, w - tw - 6));
          const ly = clamp(b.y + b.h - lh, 0, Math.max(0, h - lh));
          ctx.fillStyle = 'rgba(20, 23, 28, 0.82)';
          ctx.fillRect(lx, ly, tw + 6, lh);
          ctx.fillStyle = '#ffffff';
          ctx.textBaseline = 'top';
          ctx.fillText(sLabel, lx + 3, ly + 1.5);
        }
      }
    }

    ctx.restore();
  }

  function updateMetricsAndTelemetry(thresh) {
    const page = state.cachedPage;
    if (!page) return;
    const n = state.currentDetections.length;
    const m = state.currentColumns.length;
    const hasOrder = state.readingOrderAvailable && m > 0 && (n === 0 || state.currentDetections[0].order !== null);

    el.metricCount.textContent = hasOrder
      ? `${n.toLocaleString('ja-JP')} 字 / ${m.toLocaleString('ja-JP')} 列`
      : `${n.toLocaleString('ja-JP')} 字`;

    const roMs = state.lastRoTiming ? state.lastRoTiming.totalMs + page.roiAllMs : 0;
    const totalMs = page.detInferMs + roMs;
    el.metricInferMs.textContent = `${Math.round(totalMs).toLocaleString('ja-JP')} ms`;

    if (state.lastRoTiming) {
      const b = state.lastRoTiming;
      const gnnTotal = Math.round(page.roiAllMs + b.totalMs);
      el.metricInferMs.title =
        `前処理 ${Math.round(page.preprocessMs)} ms / 検出 ${Math.round(page.detInferMs)} ms / ` +
        `読み順計 ${gnnTotal} ms（RoI ${Math.round(page.roiAllMs)} + kNN ${Math.round(b.knnMs)} + ` +
        `文字GNN ${Math.round(b.charGnnMs)} + 列TF ${Math.round(b.colTfMs)} + ビーム ${Math.round(b.beamMs)} ms）`;
      el.timingBreakdown.textContent = `内訳: 検出 ${Math.round(page.detInferMs).toLocaleString('ja-JP')} ms ＋ 読み順 ${gnnTotal.toLocaleString('ja-JP')} ms`;
    } else {
      el.metricInferMs.title = `前処理 ${Math.round(page.preprocessMs)} ms / 検出 ${Math.round(page.detInferMs)} ms`;
      el.timingBreakdown.textContent = `内訳: 検出 ${Math.round(page.detInferMs).toLocaleString('ja-JP')} ms`;
    }

    window.__KUZUSHIJI_DEMO_STATE__ = {
      backend: state.backends.det,
      backends: { ...state.backends },
      fallbackReasons: { ...state.fallbackReasons },
      readingOrderAvailable: state.readingOrderAvailable,
      readingOrderError: state.readingOrderError,
      imageTitle: state.currentMeta?.title || '',
      imageSource: state.currentMeta?.source || '',
      origSize: [page.origW, page.origH],
      resizedSize: [page.newW, page.newH],
      tensorShape: [1, 3, page.padH, page.padW],
      threshold: thresh,
      detectionsCount: n,
      columnsCount: m,
      detInferMs: Math.round(page.detInferMs * 10) / 10,
      roiAllMs: Math.round(page.roiAllMs * 10) / 10,
      readingOrderMs: state.lastRoTiming ? Math.round((state.lastRoTiming.totalMs + page.roiAllMs) * 10) / 10 : null,
      totalInferMs: Math.round(totalMs * 10) / 10,
      readingOrderBreakdown: state.lastRoTiming
        ? {
            roiAllMs: Math.round(page.roiAllMs * 10) / 10,
            knnMs: Math.round(state.lastRoTiming.knnMs * 10) / 10,
            charGnnMs: Math.round(state.lastRoTiming.charGnnMs * 10) / 10,
            chainsMs: Math.round(state.lastRoTiming.chainsMs * 10) / 10,
            colInMs: Math.round(state.lastRoTiming.colInMs * 10) / 10,
            colTfMs: Math.round(state.lastRoTiming.colTfMs * 10) / 10,
            beamMs: Math.round(state.lastRoTiming.beamMs * 10) / 10,
          }
        : null,
      sampleOrderedBoxes: state.currentDetections.slice(0, 10).map((b) => ({
        order: b.order,
        col: b.col,
        posInCol: b.posInCol,
        x: Math.round(b.x * 10) / 10,
        y: Math.round(b.y * 10) / 10,
        w: Math.round(b.w * 10) / 10,
        h: Math.round(b.h * 10) / 10,
        score: Math.round(b.score * 1000) / 1000,
      })),
    };
  }

  /**
   * Single-flight threshold update & reading-order execution (prevents concurrent ORT session.run()).
   */
  async function applyThresholdAndReadingOrder(thresh) {
    const page = state.cachedPage;
    if (!page) return;

    // Exact prefix slice of MIN_SLIDER_THRESH NMS-kept candidates
    const all = page.allCandidates;
    let count = 0;
    while (count < all.length && all[count].score >= thresh) {
      count++;
    }
    const activeBoxes = all.slice(0, count);
    state.hoveredIndex = -1;

    if (!state.readingOrderAvailable || !state.sessions.charGnn || !state.sessions.colTf) {
      state.currentDetections = activeBoxes;
      state.currentColumns = [];
      state.lastRoTiming = null;
      el.hoverInfo.textContent = 'ボックスにカーソルを合わせるとスコアを表示します';
      updateMetricsAndTelemetry(thresh);
      renderCanvas();
      return;
    }

    // Immediate visual box update while reading order runs asynchronously
    state.currentDetections = activeBoxes;
    state.currentColumns = [];
    renderCanvas();

    if (state.roRunning) {
      state.pendingRoThresh = thresh;
      return;
    }

    state.roRunning = true;
    let runThresh = thresh;
    const gen = state.imageGeneration;

    try {
      while (true) {
        state.pendingRoThresh = null;
        if (gen !== state.imageGeneration || !state.cachedPage) break;

        const curPage = state.cachedPage;
        const curAll = curPage.allCandidates;
        let curCount = 0;
        while (curCount < curAll.length && curAll[curCount].score >= runThresh) {
          curCount++;
        }
        const curBoxes = curAll.slice(0, curCount);
        const curRoi = curPage.allRoiPooled.subarray(0, curCount * ROI_DIM);

        try {
          const roRes = await executeReadingOrder(curBoxes, curRoi, curPage.newW, curPage.newH);
          if (gen !== state.imageGeneration) break;
          state.currentDetections = roRes.orderedDetections;
          state.currentColumns = roRes.columns;
          state.lastRoTiming = roRes.breakdown;
          el.hoverInfo.textContent = 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します';
        } catch (err) {
          console.error('[kuzushiji-demo] Reading-order failed; degrading to detection-only:', err);
          if (gen !== state.imageGeneration) break;
          state.readingOrderError = err && err.message ? err.message : String(err);
          state.currentDetections = curBoxes;
          state.currentColumns = [];
          state.lastRoTiming = null;
          el.backendNote.className = 'backend-note is-warning';
          el.backendNote.textContent = `読み順推論でエラーが発生したため検出枠のみ表示しています（${state.readingOrderError}）。`;
        }

        updateMetricsAndTelemetry(runThresh);
        renderCanvas();

        if (state.pendingRoThresh !== null) {
          runThresh = state.pendingRoThresh;
        } else {
          break;
        }
      }
    } finally {
      state.roRunning = false;
    }
  }

  async function runInferenceOnCurrentImage() {
    if (!state.currentImage || state.isRunning) return;
    state.isRunning = true;
    el.rerunBtn.disabled = true;
    const gen = ++state.imageGeneration;
    // Release previous page's cached tensors before starting new inference
    state.cachedPage = null;

    try {
      const sessions = await ensureSessions();
      const backendLabel = state.backends.det === 'webgpu' ? 'WebGPU' : 'WASM (CPU)';
      showOverlay(
        `文字検出・読み順推定を実行しています（${backendLabel}）`,
        state.backends.det === 'wasm'
          ? 'CPU 推論のため数秒〜二十数秒かかる場合があります'
          : 'GPU 上で推論を実行中...'
      );

      // Yield cleanly (using setTimeout rather than rAF so background tabs never stall)
      await new Promise((resolve) => setTimeout(resolve, 32));

      const tPre0 = performance.now();
      const prep = preprocessImage(state.currentImage);
      const preprocessMs = performance.now() - tPre0;

      el.metricTensor.textContent = `${prep.padW}×${prep.padH}`;

      const tDet0 = performance.now();
      const outputs = await sessions.det.run({ images: prep.tensor });
      const detInferMs = performance.now() - tDet0;

      const hmTensor = outputs.hm_logits;
      const whTensor = outputs.wh;
      const offTensor = outputs.off;
      const featTensor = outputs.feat;

      const fh = hmTensor.dims[2];
      const fw = hmTensor.dims[3];

      const hmData = new Float32Array(await hmTensor.getData());
      const whData = new Float32Array(await whTensor.getData());
      const offData = new Float32Array(await offTensor.getData());

      if (typeof prep.tensor.dispose === 'function') prep.tensor.dispose();
      if (typeof hmTensor.dispose === 'function') hmTensor.dispose();
      if (typeof whTensor.dispose === 'function') whTensor.dispose();
      if (typeof offTensor.dispose === 'function') offTensor.dispose();

      // Decode once at MIN_SLIDER_THRESH=0.10 so greedy NMS prefix holds for all slider values >= 0.10
      const allCandidates = decodeCenterNetPeaks(
        hmData,
        whData,
        offData,
        fh,
        fw,
        prep.newW,
        prep.newH,
        prep.scale,
        MIN_SLIDER_THRESH
      );

      // Extract RoIAlign (3x3) ONCE for all >=0.10 candidates (max 11.25 MiB) and IMMEDIATELY release 96-144 MiB P2 feat!
      let allRoiPooled = new Float32Array(0);
      let roiAllMs = 0;
      if (featTensor) {
        try {
          if (state.readingOrderAvailable && RO && allCandidates.length > 0) {
            showOverlay('文字特徴（RoIAlign）と読み順 GNN を実行しています', `候補 ${allCandidates.length} 字の特徴を抽出中...`);
            await new Promise((resolve) => setTimeout(resolve, 16));
            const tRoi0 = performance.now();
            const featData = await featTensor.getData(); // avoid duplicating 100+ MB P2 buffer
            allRoiPooled = RO.roiAlign(featData, 256, fh, fw, allCandidates, 3, 0.25);
            roiAllMs = performance.now() - tRoi0;
          }
        } finally {
          if (typeof featTensor.dispose === 'function') featTensor.dispose();
        }
      }

      if (gen !== state.imageGeneration) return;

      state.cachedPage = {
        allCandidates,
        allRoiPooled,
        newW: prep.newW,
        newH: prep.newH,
        padW: prep.padW,
        padH: prep.padH,
        origW: prep.origW,
        origH: prep.origH,
        scale: prep.scale,
        detInferMs,
        preprocessMs,
        roiAllMs,
      };

      const thresh = parseFloat(el.threshSlider.value);
      await applyThresholdAndReadingOrder(thresh);
      hideOverlay();
    } catch (err) {
      console.error('[kuzushiji-demo] Inference failed:', err);
      showOverlay('推論エラーが発生しました', err.message || String(err));
      setStatus('error', '推論エラー');
    } finally {
      state.isRunning = false;
      el.rerunBtn.disabled = false;
      startPendingExternalLoad();
    }
  }

  let pendingExternalLoad = null;
  let isLoadingImage = false;

  function takePendingExternalLoad() {
    const next = pendingExternalLoad;
    pendingExternalLoad = null;
    next?.signal?.removeEventListener('abort', next.cancel);
    return next;
  }

  function startPendingExternalLoad() {
    if (isImageBusy()) return;
    const next = takePendingExternalLoad();
    if (next) next.resolve(next.load());
  }

  function queueImageLoad(load, signal) {
    takePendingExternalLoad()?.resolve({ superseded: true });
    return new Promise((resolve) => {
      const cancel = () => takePendingExternalLoad()?.resolve({ superseded: true });
      pendingExternalLoad = { load, signal, resolve, cancel };
      signal?.addEventListener('abort', cancel, { once: true });
    });
  }

  function isImageBusy() {
    return isLoadingImage || state.isRunning;
  }

  async function loadSourceImage(src, meta, signal) {
    isLoadingImage = true;
    const wasDisabled = el.rerunBtn.disabled;
    el.rerunBtn.disabled = true;
    try {
      await loadImageFromUrl(src, meta, signal);
    } finally {
      isLoadingImage = false;
      el.rerunBtn.disabled = wasDisabled;
    }
  }

  function loadImageFromUrl(src, meta, signal) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      const cancel = () => {
        img.onload = null;
        img.onerror = null;
        img.removeAttribute('src');
        reject(signal.reason);
      };
      if (signal?.aborted) {
        reject(signal.reason);
        return;
      }
      signal?.addEventListener('abort', cancel, { once: true });
      img.onload = () => {
        signal?.removeEventListener('abort', cancel);
        state.currentImage = img;
        state.currentMeta = meta;
        state.cachedPage = null;
        state.currentDetections = [];
        state.currentColumns = [];
        state.lastRoTiming = null;
        state.hoveredIndex = -1;
        el.currentImageTitle.textContent = meta.title;
        el.currentImageSource.textContent = `${meta.source}（${img.naturalWidth}×${img.naturalHeight}px）`;
        el.timingBreakdown.textContent = '';
        renderCanvas();
        resolve(img);
      };
      img.onerror = () => {
        signal?.removeEventListener('abort', cancel);
        reject(new Error(`画像の読み込みに失敗しました: ${src}`));
      };
      img.src = src;
    });
  }

  async function selectSample(sample, notify = true) {
    if (notify) {
      window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', {
        detail: { kind: 'sample', sampleId: sample.id },
      }));
    }
    if (isImageBusy()) return queueImageLoad(() => selectSample(sample, false));
    state.selectedSampleId = sample.id;
    updateSampleRadioUI();
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta });
      await runInferenceOnCurrentImage();
    } catch (err) {
      showOverlay('画像読込エラー', err.message || String(err));
      startPendingExternalLoad();
    }
  }

  async function handleUserFile(file, customMeta = null, signal, notify = true) {
    if (!file || signal?.aborted) return { superseded: true };
    if (!file.type.startsWith('image/')) {
      showOverlay('未対応のファイル形式です', 'JPEG・PNG・WebP などの画像ファイルを選択してください。');
      return;
    }
    const kind = customMeta?.kind || 'file';
    if (notify && kind === 'file') {
      window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', { detail: { kind } }));
    }
    if (isImageBusy()) {
      return queueImageLoad(() => handleUserFile(file, customMeta, signal, false), signal);
    }
    try {
      if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = URL.createObjectURL(file);
      await loadSourceImage(state.objectUrl, {
        title: customMeta?.title || file.name,
        source: customMeta?.source || `ローカル画像（${(file.size / 1024).toFixed(1)} KB）`,
      }, signal);
      state.selectedSampleId = null;
      updateSampleRadioUI();
      if (kind !== 'file') {
        window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', { detail: { kind } }));
      }
      await runInferenceOnCurrentImage();
    } catch (err) {
      if (signal?.aborted) return { superseded: true };
      showOverlay('画像読込エラー', err.message || String(err));
      return { failed: true };
    } finally {
      startPendingExternalLoad();
    }
  }

  window.KuzushijiImageIngress = {
    loadBlob(blob, meta = {}) {
      const mime = blob.type.startsWith('image/') ? blob.type : 'image/jpeg';
      const ext = mime.includes('png') ? 'png' : mime.includes('webp') ? 'webp' : 'jpg';
      const file = new File([blob], meta.fileName || `iiif_page.${ext}`, { type: mime });
      return handleUserFile(file, {
        kind: meta.kind || 'iiif',
        title: meta.title || file.name,
        source: meta.source || 'IIIF / URL 画像',
      }, meta.signal);
    },
    isBusy: isImageBusy,
  };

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

      btn.addEventListener('click', () => selectSample(s));
      el.sampleList.appendChild(btn);
    }
  }

  function bindEvents() {
    el.threshSlider.value = DEFAULT_SCORE_THRESH.toFixed(2);
    el.threshValue.textContent = DEFAULT_SCORE_THRESH.toFixed(2);

    el.threshSlider.addEventListener('input', () => {
      const v = parseFloat(el.threshSlider.value);
      el.threshValue.textContent = v.toFixed(2);
      applyThresholdAndReadingOrder(v);
    });

    el.toggleBoxes.addEventListener('change', renderCanvas);
    el.toggleOrder.addEventListener('change', renderCanvas);
    el.togglePath.addEventListener('change', renderCanvas);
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
      if (!state.currentDetections.length) return;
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
          const orderStr = b.order !== null
            ? `読み順 #${b.order}（第 ${b.col} 列・${b.posInCol}/${b.colSize} 字目）｜`
            : '';
          el.hoverInfo.textContent = `${orderStr}スコア ${b.score.toFixed(3)} ｜ 位置 (${Math.round(b.x)}, ${Math.round(b.y)}) サイズ ${Math.round(b.w)}×${Math.round(b.h)} px`;
        } else {
          el.hoverInfo.textContent = 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します';
        }
        renderCanvas();
      }
    });

    el.canvas.addEventListener('mouseleave', () => {
      if (state.hoveredIndex !== -1) {
        state.hoveredIndex = -1;
        el.hoverInfo.textContent = 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します';
        renderCanvas();
      }
    });
  }

  // Bootstrap
  buildSampleList();
  bindEvents();
  selectSample(SAMPLES[0]);
})();
