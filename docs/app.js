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
 * iOS / iPadOS の推論は既定で WASM を使用します。?webgpu=1 は文字検出だけを対象とする実験モードです。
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
  const MAX_IMAGE_LONG_SIDE = 1536;
  const MAX_MOBILE_PIXELS = 1280 * 960;
  const MIN_IOS_GPU_BUFFER_BYTES = 128 * 1024 * 1024;
  const MAX_GPU_BUFFER_BYTES = 512 * 1024 * 1024;
  const IOS_WEBGPU_GUARD_KEY = 'kuzushiji_ios_webgpu_guard';
  const IOS_WEBGPU_TRIPPED_REASON = '前回の iOS WebGPU 実行時にタブが再読み込みされたため、安全な WASM モードへ自動切替しました';
  const ENV = detectRuntimeEnv();
  window.__KUZUSHIJI_RUNTIME_ENV__ = Object.freeze({ ...ENV });

  function detectRuntimeEnv() {
    const ua = navigator.userAgent;
    const isIOS = /iPad|iPhone|iPod/i.test(ua) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    const isMobile = isIOS || navigator.userAgentData?.mobile === true ||
      /Android|Mobile|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua);
    const params = new URLSearchParams(window.location.search);
    const webgpuOptIn = params.get('webgpu') === '1';
    const iosWebGpuTripped = isIOS && webgpuOptIn && readIosWebGpuGuard() === 'inflight';
    const iosWebGpuEnabled = isIOS && webgpuOptIn && !iosWebGpuTripped;
    const allowWebGpu = !isIOS || iosWebGpuEnabled;
    return {
      isIOS,
      isMobile,
      detLongSide: isMobile ? 1280 : LONG_SIDE,
      maxMobilePixels: MAX_MOBILE_PIXELS,
      allowWebGpu,
      iosWebGpuEnabled,
      iosWebGpuTripped,
      ortBundle: allowWebGpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js',
      wasmNumThreads: !isMobile && typeof self !== 'undefined' && self.crossOriginIsolated
        ? Math.min(4, navigator.hardwareConcurrency || 4)
        : 1,
    };
  }

  function readIosWebGpuGuard() {
    try {
      return window.sessionStorage.getItem(IOS_WEBGPU_GUARD_KEY);
    } catch {
      return null;
    }
  }

  function writeIosWebGpuGuard(value) {
    try {
      if (value === null) window.sessionStorage.removeItem(IOS_WEBGPU_GUARD_KEY);
      else window.sessionStorage.setItem(IOS_WEBGPU_GUARD_KEY, value);
      return true;
    } catch {
      return false;
    }
  }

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
    sessionPromises: { det: null, charGnn: null, colTf: null },
    readingOrderAvailable: Boolean(RO),
    readingOrderError: RO ? '' : 'reading_order.js が読み込まれていません',
    isRunning: false,
    roRunning: false,
    pendingRoThresh: null,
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

  function errorMessage(error) {
    return error?.message || String(error);
  }

  function reportError(title, error, overlayTitle = null) {
    const message = errorMessage(error);
    setStatus('error', title);
    el.backendNote.className = 'backend-note is-error';
    el.backendNote.textContent = `${title}: ${message}`;
    if (overlayTitle) showOverlay(overlayTitle, message);
  }

  function mobileBackendNote() {
    return `モバイル: 入力長辺 ${ENV.detLongSide}px、余白を加える前の面積は ${ENV.maxMobilePixels.toLocaleString('ja-JP')} 画素まで。WASM は ${ENV.wasmNumThreads} スレッド。`;
  }

  function updateBackendReadout() {
    const { det, charGnn, colTf } = state.backends;
    if (!det) return;
    const providers = state.readingOrderAvailable ? [det, charGnn, colTf] : [det];
    const hasWebGpu = providers.includes('webgpu');
    const hasWasm = providers.includes('wasm');
    const allReady = providers.every(Boolean);
    const reason = state.fallbackReasons.det || state.fallbackReasons.charGnn || state.fallbackReasons.colTf;
    let note;

    el.backendNote.className = 'backend-note';
    el.metricBackend.textContent = hasWebGpu ? (hasWasm ? 'WebGPU + WASM' : 'WebGPU') : 'WASM (CPU)';
    if (!state.readingOrderAvailable) {
      setStatus(det, `${det === 'webgpu' ? 'WebGPU' : 'WASM'}（検出のみ）`);
      el.backendNote.className = 'backend-note is-warning';
      note = `読み順推定を利用できないため、検出枠だけを表示します（${state.readingOrderError}）。`;
      if (reason) note += ` ${reason}。`;
    } else if (hasWebGpu && hasWasm) {
      setStatus('webgpu', 'WebGPU + WASM 併用');
      el.backendNote.className = 'backend-note is-warning';
      note = `検出: ${det} / 文字 GNN: ${charGnn || '未読込'} / 列 TF: ${colTf || '未読込'}。`;
      if (reason) note += ` WASM への切替理由: ${reason}。`;
    } else if (hasWebGpu) {
      setStatus('webgpu', allReady ? 'WebGPU 稼働中（全段）' : 'WebGPU 稼働中');
      note = allReady ? '検出・読み順推定の全段を WebGPU で実行します。' : '初期化済みのモデルは WebGPU で実行します。';
    } else {
      setStatus('wasm', ENV.isIOS ? 'WASM（CPU）' : 'WASM（CPU フォールバック）');
      if (!ENV.isIOS || ENV.iosWebGpuTripped || ENV.iosWebGpuEnabled) el.backendNote.className = 'backend-note is-warning';
      note = reason ? `${reason}。` : 'WASM（CPU）で実行します。';
    }
    el.backendNote.textContent = ENV.isMobile ? `${note} ${mobileBackendNote()}` : note;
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
    if (!resp.body || !Number.isSafeInteger(contentLength) || contentLength <= 0) {
      showOverlay(`${label} を読み込んでいます`, 'モデルデータを展開中...', basePct + spanPct * 0.5);
      return new Uint8Array(await resp.arrayBuffer());
    }

    let merged = new Uint8Array(contentLength);
    const reader = resp.body.getReader();
    let received = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const end = received + value.byteLength;
        if (end > merged.byteLength) {
          const grown = new Uint8Array(Math.max(end, merged.byteLength * 2));
          grown.set(merged);
          merged = grown;
        }
        merged.set(value, received);
        received = end;
        const pct = basePct + Math.min(1, received / contentLength) * spanPct;
        const mbDone = (received / 1e6).toFixed(1);
        const mbTotal = (contentLength / 1e6).toFixed(1);
        showOverlay(`${label} をダウンロードしています`, `${mbDone} MB / ${mbTotal} MB (${Math.round(pct)}%)`, pct);
      }
      return merged.subarray(0, received);
    } finally {
      reader.releaseLock();
    }
  }

  let ortPromise = null;
  let webGpuProbePromise = null;
  let webGpuDevice = null;
  let webGpuFailureReason = '';
  let pageDisposed = false;
  const pageAbortController = new AbortController();

  function createScopedSignal(signal) {
    if (!signal) return { signal: pageAbortController.signal, cleanup() {} };
    const ctrl = new AbortController();
    const abortFrom = (src) => {
      if (!ctrl.signal.aborted) ctrl.abort(src.reason);
    };
    if (pageAbortController.signal.aborted) {
      abortFrom(pageAbortController.signal);
      return { signal: ctrl.signal, cleanup() {} };
    }
    if (signal.aborted) {
      abortFrom(signal);
      return { signal: ctrl.signal, cleanup() {} };
    }
    const onPageAbort = () => abortFrom(pageAbortController.signal);
    const onExtAbort = () => abortFrom(signal);
    pageAbortController.signal.addEventListener('abort', onPageAbort, { once: true });
    signal.addEventListener('abort', onExtAbort, { once: true });
    return {
      signal: ctrl.signal,
      cleanup() {
        pageAbortController.signal.removeEventListener('abort', onPageAbort);
        signal.removeEventListener('abort', onExtAbort);
      },
    };
  }

  function destroyWebGpuDevice() {
    const device = webGpuDevice;
    webGpuDevice = null;
    device?.destroy();
  }

  function assertPageActive() {
    if (pageDisposed) throw new DOMException('ページの終了に伴い処理を中止しました', 'AbortError');
  }

  function ensureOrtLoaded(bundle = ENV.ortBundle) {
    if (!ortPromise) {
      ortPromise = (async () => {
        if (typeof window.ort === 'undefined') {
          const script = document.createElement('script');
          script.src = `${ORT_WASM_CDN}${bundle}`;
          script.async = true;
          let timer;
          try {
            await new Promise((resolve, reject) => {
              script.onload = () => resolve();
              script.onerror = () => reject(new Error('ONNX Runtime Web の読み込みに失敗しました。ネットワーク接続を確認してください。'));
              timer = setTimeout(() => reject(new Error('ONNX Runtime Web の読み込みがタイムアウトしました。')), 30_000);
              document.head.appendChild(script);
            });
            if (typeof window.ort === 'undefined') throw new Error('ONNX Runtime Web が初期化されませんでした。');
          } catch (err) {
            script.remove();
            throw err;
          } finally {
            clearTimeout(timer);
            script.onload = null;
            script.onerror = null;
          }
        }

        const runtime = window.ort;
        runtime.env.wasm.wasmPaths = ORT_WASM_CDN;
        runtime.env.wasm.numThreads = ENV.wasmNumThreads;
        runtime.env.wasm.simd = true;
        runtime.env.wasm.proxy = false;
        return runtime;
      })().catch((err) => {
        ortPromise = null;
        throw err;
      });
    }
    return ortPromise;
  }

  function markIosWebGpuInFlight() {
    if (ENV.iosWebGpuEnabled && !writeIosWebGpuGuard('inflight')) {
      throw new Error('タブの再読み込みを検知する記録を保存できないため、WASM で実行します');
    }
  }

  function probeWebGpuOnce() {
    if (!webGpuProbePromise) {
      webGpuProbePromise = (async () => {
        if (!ENV.allowWebGpu) {
          const reason = ENV.iosWebGpuTripped ? IOS_WEBGPU_TRIPPED_REASON :
            'iOS / iPadOS では安定性のため WebGPU を使用せず WASM で実行します';
          return { available: false, reason };
        }
        try {
          assertPageActive();
          markIosWebGpuInFlight();
          const gpu = navigator.gpu;
          if (!gpu) return { available: false, reason: 'このブラウザまたは実行環境は WebGPU に対応していません' };
          const adapter = await gpu.requestAdapter();
          assertPageActive();
          if (!adapter) return { available: false, reason: 'GPU アダプタを取得できませんでした' };

          const limits = adapter.limits;
          const desiredBinding = Math.min(limits?.maxStorageBufferBindingSize || 0, MAX_GPU_BUFFER_BYTES);
          const desiredBuffer = Math.min(limits?.maxBufferSize || 0, MAX_GPU_BUFFER_BYTES);
          if (ENV.iosWebGpuEnabled && Math.min(desiredBinding, desiredBuffer) < MIN_IOS_GPU_BUFFER_BYTES) {
            return { available: false, reason: 'GPU バッファの上限が 128 MiB 未満のため、WASM で実行します' };
          }
          const requiredLimits = {
            maxStorageBufferBindingSize: desiredBinding || undefined,
            maxBufferSize: desiredBuffer || undefined,
            maxComputeWorkgroupStorageSize: limits?.maxComputeWorkgroupStorageSize,
            maxComputeInvocationsPerWorkgroup: limits?.maxComputeInvocationsPerWorkgroup,
          };
          const requiredFeatures = adapter.features?.has('shader-f16') ? ['shader-f16'] : [];
          let device;
          if (ENV.iosWebGpuEnabled) {
            try {
              device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
            } catch (reqErr) {
              assertPageActive();
              return {
                available: false,
                reason: `iOS 実験用 WebGPU の安全なデバイス設定を取得できなかったため、WASM で実行します (${errorMessage(reqErr)})`,
              };
            }
            const actualBinding = device.limits?.maxStorageBufferBindingSize || 0;
            const actualBuffer = device.limits?.maxBufferSize || 0;
            if (Math.min(actualBinding, actualBuffer) < MIN_IOS_GPU_BUFFER_BYTES) {
              device.destroy?.();
              return {
                available: false,
                reason: 'iOS 実験用 WebGPU デバイスのバッファ上限が 128 MiB 未満のため、WASM で実行します',
              };
            }
          } else {
            try {
              device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
            } catch (reqErr) {
              assertPageActive();
              console.warn('[kuzushiji-demo] WebGPU requiredLimits request failed; retrying default device:', reqErr);
              device = await adapter.requestDevice();
            }
          }
          webGpuDevice = device;
          assertPageActive();
          const markFailed = (reason) => {
            if (webGpuDevice === device && !webGpuFailureReason) webGpuFailureReason = reason;
          };
          device.lost.then(
            (info) => markFailed(`WebGPU デバイスを失いました${info?.message ? `: ${info.message}` : ''}`),
            (err) => markFailed(`WebGPU デバイスのエラー: ${errorMessage(err)}`)
          );
          device.addEventListener?.('uncapturederror', (event) => {
            markFailed(`WebGPU デバイスのエラー: ${errorMessage(event.error)}`);
          });

          return { available: true, reason: '' };
        } catch (err) {
          destroyWebGpuDevice();
          return { available: false, reason: errorMessage(err) };
        }
      })();
    }
    return webGpuProbePromise;
  }

  function createWasmSession(bytes) {
    assertPageActive();
    const options = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    if (ENV.isMobile) {
      Object.assign(options, { enableCpuMemArena: false, enableMemPattern: false, executionMode: 'sequential' });
    }
    return window.ort.InferenceSession.create(bytes, options);
  }

  async function createSessionWithFallback(bytes, key, label, webGpuProbe) {
    assertPageActive();
    let reason = webGpuProbe?.reason || (webGpuProbe ? webGpuFailureReason : '');
    if (webGpuProbe?.available && webGpuDevice && !webGpuFailureReason) {
      try {
        showOverlay(`${label} を WebGPU で初期化しています`, 'シェーダと重みを準備中...', 96);
        markIosWebGpuInFlight();
        try {
          const env = window.ort.env?.webgpu;
          if (env) {
            env.device = webGpuDevice;
            env.validateInputContent = false;
          }
        } catch (err) {
          console.warn('[kuzushiji-demo] WebGPU の環境設定を変更できませんでした:', err);
        }
        // ONNX Runtime Web のネイティブ実行プロバイダーはセッションの device 設定を参照します。
        const provider = { name: 'webgpu', device: webGpuDevice };
        if (ENV.iosWebGpuEnabled) {
          Object.assign(provider, { preferredLayout: 'NHWC', storageBufferCacheMode: 'disabled' });
        }
        const session = await window.ort.InferenceSession.create(bytes, {
          executionProviders: [provider],
          graphOptimizationLevel: 'all',
        });
        if (webGpuFailureReason || pageDisposed) {
          await releaseSession(session);
          assertPageActive();
          throw new Error(webGpuFailureReason);
        }
        state.backends[key] = 'webgpu';
        state.fallbackReasons[key] = '';
        return session;
      } catch (err) {
        assertPageActive();
        reason = errorMessage(err);
        console.warn(`[kuzushiji-demo] WebGPU init failed for ${key}, falling back to WASM:`, err);
      }
    }
    if (ENV.iosWebGpuEnabled && key === 'det') destroyWebGpuDevice();

    showOverlay(`${label} を WASM（CPU）で初期化しています`, 'モデルを準備中...', 98);
    const session = await createWasmSession(bytes);
    state.backends[key] = 'wasm';
    state.fallbackReasons[key] = reason;
    return session;
  }

  const MODEL_LOAD = {
    det: { label: '検出モデル（Stage 1）', basePct: 0, spanPct: 76 },
    charGnn: { label: '文字 GNN（Stage 2）', basePct: 76, spanPct: 12 },
    colTf: { label: '列 Transformer（Stage 3）', basePct: 88, spanPct: 8 },
  };

  async function ensureSession(key) {
    if (state.sessions[key]) return state.sessions[key];
    if (!state.sessionPromises[key]) {
      state.sessionPromises[key] = (async () => {
        const { label, basePct, spanPct } = MODEL_LOAD[key];
        setStatus('loading', 'モデル読込中...');
        showOverlay(`${label} を読み込んでいます`, '実行環境とモデルデータを準備中...', basePct);
        const useWasmOnly = ENV.iosWebGpuEnabled && key !== 'det';
        const webGpuProbe = useWasmOnly ? null : await probeWebGpuOnce();
        assertPageActive();
        const bundle = ENV.iosWebGpuEnabled && webGpuProbe && (!webGpuProbe.available || webGpuFailureReason)
          ? 'ort.wasm.min.js'
          : ENV.ortBundle;
        await ensureOrtLoaded(bundle);
        assertPageActive();
        const bytes = await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct);
        const session = await createSessionWithFallback(bytes, key, label, webGpuProbe);
        if (pageDisposed) {
          await releaseSession(session);
          assertPageActive();
        }
        state.sessions[key] = session;
        if (key !== 'det') state.modelBytes[key] = state.backends[key] === 'webgpu' ? bytes : null;
        updateBackendReadout();
        return session;
      })().finally(() => {
        state.sessionPromises[key] = null;
      });
    }
    return state.sessionPromises[key];
  }

  function ensureDetSession() {
    return ensureSession('det');
  }

  function ensureCharGnnSession() {
    return ensureSession('charGnn');
  }

  function ensureColTfSession() {
    return ensureSession('colTf');
  }

  function disposeTensor(tensor) {
    try {
      tensor?.dispose?.();
    } catch (err) {
      console.warn('[kuzushiji-demo] Tensor disposal failed:', err);
    }
  }

  async function releaseSession(session) {
    try {
      await session?.release?.();
    } catch (err) {
      console.warn('[kuzushiji-demo] Session release failed:', err);
    }
  }

  async function runSessionWithFallback(key, feeds) {
    assertPageActive();
    const session = state.sessions[key];
    if (state.backends[key] !== 'webgpu') return session.run(feeds);

    try {
      if (webGpuFailureReason) throw new Error(webGpuFailureReason);
      markIosWebGpuInFlight();
      const outputs = await session.run(feeds);
      if (webGpuFailureReason || pageDisposed) {
        Object.values(outputs).forEach(disposeTensor);
        assertPageActive();
        throw new Error(webGpuFailureReason);
      }
      return outputs;
    } catch (err) {
      assertPageActive();
      const msg = webGpuFailureReason || errorMessage(err);
      console.warn(`[kuzushiji-demo] WebGPU run() failed for ${key}, retrying on WASM:`, err);
      state.sessions[key] = null;
      state.backends[key] = null;
      await releaseSession(session);
      if (ENV.iosWebGpuEnabled) destroyWebGpuDevice();
      assertPageActive();
      const { label, basePct, spanPct } = MODEL_LOAD[key];
      const bytes = (key === 'det' ? null : state.modelBytes[key]) ??
        await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct);
      if (key !== 'det') state.modelBytes[key] = null;
      showOverlay(`${label} を WASM（CPU）で初期化しています`, 'WebGPU エラーのため WASM で再試行します。');
      const wasmSession = await createWasmSession(bytes);
      if (pageDisposed) {
        await releaseSession(wasmSession);
        assertPageActive();
      }
      state.sessions[key] = wasmSession;
      state.backends[key] = 'wasm';
      state.fallbackReasons[key] = `WebGPU 推論時エラー: ${msg}`;
      updateBackendReadout();
      return wasmSession.run(feeds);
    }
  }

  function runDetSession(feeds) {
    return runSessionWithFallback('det', feeds);
  }

  function runReadingOrderSession(key, feeds) {
    return runSessionWithFallback(key, feeds);
  }

  /**
   * 画像の前処理:
   * - デスクトップは長辺 1536px。モバイルは長辺 1280px と面積の上限を両方適用します。
   * - Normalize to [0, 1] then ImageNet mean/std
   * - Bottom-right zero-pad to multiple of 32
   */
  function preprocessImage(img) {
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    const longSideScale = ENV.detLongSide / Math.max(origW, origH);
    const areaScale = ENV.isMobile ? Math.sqrt(ENV.maxMobilePixels / Math.max(1, origW * origH)) : Infinity;
    const scale = Math.min(longSideScale, areaScale);
    const roundDimension = areaScale < longSideScale ? Math.floor : Math.round;
    const newW = Math.max(1, roundDimension(origW * scale));
    const newH = Math.max(1, roundDimension(origH * scale));
    const padW = ceilToMultiple(newW, PAD_DIVISOR);
    const padH = ceilToMultiple(newH, PAD_DIVISOR);

    const offscreen = document.createElement('canvas');
    let rgba;
    try {
      offscreen.width = newW;
      offscreen.height = newH;
      const octx = offscreen.getContext('2d', { willReadFrequently: true });
      octx.imageSmoothingEnabled = true;
      octx.imageSmoothingQuality = 'high';
      octx.drawImage(img, 0, 0, newW, newH);
      rgba = octx.getImageData(0, 0, newW, newH).data;
    } finally {
      offscreen.width = 0;
      offscreen.height = 0;
    }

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

    const tensor = new window.ort.Tensor('float32', data, [1, 3, padH, padW]);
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
  function decodeCenterNetPeaks(hmLogits, wh, off, fh, fw, newW, newH, scale, scoreThresh, origW = newW / scale, origH = newH / scale) {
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
    const invScaleX = ENV.isMobile ? origW / Math.max(1, newW) : 1.0 / scale;
    const invScaleY = ENV.isMobile ? origH / Math.max(1, newH) : 1.0 / scale;
    const detections = [];

    for (let i = 0; i < candidates.length; i++) {
      if (suppressed[i]) continue;
      const a = candidates[i];

      const rw = Math.max(1.0, a.x2 - a.x1);
      const rh = Math.max(1.0, a.y2 - a.y1);
      detections.push({
        // Original image space (for Canvas display)
        x: a.x1 * invScaleX,
        y: a.y1 * invScaleY,
        w: rw * invScaleX,
        h: rh * invScaleY,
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

    await ensureCharGnnSession();

    // 1. JS k-NN graph & character geometric features
    const tKnn0 = performance.now();
    const graph = RO.buildCharGraphAndGeo(activeBoxes, newW, newH, KNN_K);
    breakdown.knnMs = performance.now() - tKnn0;

    // 2. Stage 2: Char GNN ONNX
    const tChar0 = performance.now();
    const charFeeds = {};
    let charHData;
    let nextLogitsData;
    let charOut = null;
    try {
      const Tensor = window.ort.Tensor;
      const roiCopy = new Float32Array(activeRoiSlice);
      charFeeds.roi_pooled = new Tensor('float32', roiCopy, [n, ROI_DIM]);
      charFeeds.node_geo = new Tensor('float32', graph.nodeGeo, [n, 67]);
      charFeeds.knn_idx = new Tensor('int32', graph.knnIdx, [n, KNN_K]);
      charFeeds.knn_valid_f = new Tensor('float32', graph.knnValidF, [n, KNN_K]);
      charFeeds.edge_attr = new Tensor('float32', graph.edgeAttr, [n, KNN_K, 10]);
      charOut = await runReadingOrderSession('charGnn', charFeeds);
      charHData = new Float32Array(await charOut.char_h.getData());
      nextLogitsData = new Float32Array(await charOut.next_logits.getData());
    } finally {
      Object.values(charFeeds).forEach(disposeTensor);
      if (charOut) Object.values(charOut).forEach(disposeTensor);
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
      await ensureColTfSession();

      // 4. JS Column geometric inputs
      const tCi0 = performance.now();
      const ci = RO.buildColumnInputs(chains, activeBoxes, newW, newH);
      breakdown.colInMs = performance.now() - tCi0;

      // 5. Stage 3: Column Pooling + Column Transformer ONNX
      const tCol0 = performance.now();
      const colFeeds = {};
      let colTransData;
      let colOrderAData;
      let colOut = null;
      try {
        const Tensor = window.ort.Tensor;
        colFeeds.char_h = new Tensor('float32', charHData, [n, 256]);
        colFeeds.member_mask_f = new Tensor('float32', ci.memberMaskF, [m, n]);
        colFeeds.col_start_idx = new Tensor('int32', ci.colStartIdx, [m]);
        colFeeds.col_end_idx = new Tensor('int32', ci.colEndIdx, [m]);
        colFeeds.col_geo = new Tensor('float32', ci.colGeo, [m, 67]);
        colFeeds.pair_feat = new Tensor('float32', ci.pairFeat, [m, m, 8]);
        colFeeds.trans_keep_mask = new Tensor('float32', ci.transKeepMask, [m + 1, m + 1]);
        colOut = await runReadingOrderSession('colTf', colFeeds);
        colTransData = new Float32Array(await colOut.col_trans_logits.getData());
        colOrderAData = new Float32Array(await colOut.col_order_a.getData());
      } finally {
        Object.values(colFeeds).forEach(disposeTensor);
        if (colOut) Object.values(colOut).forEach(disposeTensor);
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
      env: { ...ENV },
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
    if (!page || isLoadingImage) return;

    if (state.roRunning) {
      state.pendingRoThresh = thresh;
      return;
    }

    state.roRunning = true;
    el.rerunBtn.disabled = true;
    let runThresh = thresh;
    try {
      do {
        state.pendingRoThresh = null;
        const all = page.allCandidates;
        let count = 0;
        while (count < all.length && all[count].score >= runThresh) count++;
        const activeBoxes = all.slice(0, count);
        state.hoveredIndex = -1;
        state.currentDetections = activeBoxes;
        state.currentColumns = [];
        state.lastRoTiming = null;
        el.hoverInfo.textContent = 'ボックスにカーソルを合わせるとスコアを表示します';

        if (state.readingOrderAvailable) {
          renderCanvas();
          try {
            const roiSlice = page.allRoiPooled.subarray(0, count * ROI_DIM);
            const result = await executeReadingOrder(activeBoxes, roiSlice, page.newW, page.newH);
            state.currentDetections = result.orderedDetections;
            state.currentColumns = result.columns;
            state.lastRoTiming = result.breakdown;
            el.hoverInfo.textContent = 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します';
          } catch (err) {
            console.warn('[kuzushiji-demo] Reading-order failed; degrading to detection-only:', err);
            state.readingOrderAvailable = false;
            state.readingOrderError = errorMessage(err);
            updateBackendReadout();
          }
        }
        updateMetricsAndTelemetry(runThresh);
        renderCanvas();
        runThresh = state.pendingRoThresh;
      } while (runThresh !== null);
    } finally {
      state.roRunning = false;
      if (!state.isRunning) {
        hideOverlay();
        el.rerunBtn.disabled = !state.currentImage;
        startPendingExternalLoad();
      }
    }
  }

  async function copyAndDisposeOutput(outputs, key) {
    const tensor = outputs[key];
    const data = new Float32Array(await tensor.getData());
    disposeTensor(tensor);
    delete outputs[key];
    return data;
  }

  async function runInferenceOnCurrentImage() {
    if (!state.currentImage || isImageBusy()) return;
    state.isRunning = true;
    el.rerunBtn.disabled = true;
    // Release previous page's cached tensors before starting new inference
    state.cachedPage = null;

    let prep = null;
    let outputs = null;
    let guardResult = null;
    try {
      if (RO && !state.readingOrderAvailable) {
        state.readingOrderAvailable = true;
        state.readingOrderError = '';
      }
      await ensureDetSession();
      updateBackendReadout();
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
      prep = preprocessImage(state.currentImage);
      const preprocessMs = performance.now() - tPre0;

      el.metricTensor.textContent = `${prep.padW}×${prep.padH}`;

      const tDet0 = performance.now();
      outputs = await runDetSession({ images: prep.tensor });
      disposeTensor(prep.tensor);
      prep.tensor = null;
      const detInferMs = performance.now() - tDet0;

      const [, , fh, fw] = outputs.hm_logits.dims;
      const hmData = await copyAndDisposeOutput(outputs, 'hm_logits');
      const whData = await copyAndDisposeOutput(outputs, 'wh');
      const offData = await copyAndDisposeOutput(outputs, 'off');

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
        MIN_SLIDER_THRESH,
        prep.origW,
        prep.origH
      );

      // Extract RoIAlign (3x3) ONCE for all >=0.10 candidates (max 11.25 MiB) and IMMEDIATELY release 96-144 MiB P2 feat!
      let allRoiPooled = new Float32Array(0);
      let roiAllMs = 0;
      try {
        const featTensor = outputs.feat;
        if (featTensor && state.readingOrderAvailable && allCandidates.length > 0) {
          showOverlay('文字特徴（RoIAlign）と読み順 GNN を実行しています', `候補 ${allCandidates.length} 字の特徴を抽出中...`);
          await new Promise((resolve) => setTimeout(resolve, 16));
          const tRoi0 = performance.now();
          const featData = await featTensor.getData(); // 特徴マップのコピーはメモリ消費を増やすため避ける
          allRoiPooled = RO.roiAlign(featData, 256, fh, fw, allCandidates, 3, 0.25);
          roiAllMs = performance.now() - tRoi0;
        }
      } finally {
        disposeTensor(outputs.feat);
        delete outputs.feat;
      }
      Object.values(outputs).forEach(disposeTensor);
      outputs = null;

      assertPageActive();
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
      assertPageActive();
      updateBackendReadout();
      hideOverlay();
      if (!state.readingOrderError) {
        if (state.backends.det === 'wasm') guardResult = 'fallback';
        else if (!webGpuFailureReason) guardResult = 'ok';
      }
    } catch (err) {
      if (pageDisposed) return;
      console.error('[kuzushiji-demo] Inference failed:', err);
      reportError('推論エラー', err, '推論エラーが発生しました');
    } finally {
      disposeTensor(prep?.tensor);
      if (outputs) Object.values(outputs).forEach(disposeTensor);
      if (ENV.iosWebGpuEnabled && !pageDisposed) writeIosWebGpuGuard(guardResult);
      state.isRunning = false;
      el.rerunBtn.disabled = !state.currentImage;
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
    return pageDisposed || isLoadingImage || state.isRunning || state.roRunning;
  }

  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  async function loadSourceImage(src, meta, signal) {
    assertPageActive();
    isLoadingImage = true;
    el.rerunBtn.disabled = true;
    const scoped = createScopedSignal(signal);
    let createdObjectUrl = null;
    try {
      const img = await loadImageFromUrl(src, scoped.signal);
      assertPageActive();
      const shouldDownscale = ENV.isMobile;
      const { img: finalImg, origW, origH, wasDownscaled, objectUrl } = shouldDownscale
        ? await downscaleImageIfNeeded(img, MAX_IMAGE_LONG_SIDE, scoped.signal, meta?.mimeType || '')
        : { img, origW: img.naturalWidth, origH: img.naturalHeight, wasDownscaled: false, objectUrl: null };
      createdObjectUrl = objectUrl || null;
      if (pageDisposed || scoped.signal.aborted) {
        if (createdObjectUrl) {
          URL.revokeObjectURL(createdObjectUrl);
          createdObjectUrl = null;
        }
        assertPageActive();
        throw scoped.signal.reason;
      }
      if (wasDownscaled) {
        revokeObjectUrl();
        state.objectUrl = createdObjectUrl;
        createdObjectUrl = null;
      }

      state.currentImage = finalImg;
      state.currentMeta = meta;
      state.cachedPage = null;
      state.currentDetections = [];
      state.currentColumns = [];
      state.lastRoTiming = null;
      state.hoveredIndex = -1;
      el.currentImageTitle.textContent = meta.title;
      const finalSize = `${finalImg.naturalWidth}×${finalImg.naturalHeight}px`;
      el.currentImageSource.textContent = wasDownscaled
        ? `${meta.source}（${origW}×${origH}px → ${finalSize} に縮小）`
        : `${meta.source}（${finalSize}）`;
      el.timingBreakdown.textContent = '';
      renderCanvas();
    } catch (err) {
      if (createdObjectUrl) URL.revokeObjectURL(createdObjectUrl);
      revokeObjectUrl();
      throw err;
    } finally {
      scoped.cleanup();
      isLoadingImage = false;
      el.rerunBtn.disabled = pageDisposed || !state.currentImage;
    }
  }

  async function downscaleImageIfNeeded(img, maxLongSide = MAX_IMAGE_LONG_SIDE, signal, mimeType = '') {
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    const longSide = Math.max(origW, origH);
    if (longSide <= maxLongSide) return { img, origW, origH, wasDownscaled: false, objectUrl: null };

    const canvas = document.createElement('canvas');
    let blob;
    try {
      canvas.width = Math.max(1, Math.round(origW * maxLongSide / longSide));
      canvas.height = Math.max(1, Math.round(origH * maxLongSide / longSide));
      const resizeCtx = canvas.getContext('2d');
      resizeCtx.imageSmoothingQuality = 'high';
      resizeCtx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const preferJpeg = mimeType === 'image/jpeg';
      blob = preferJpeg
        ? await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92))
        : await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
      if (!blob) {
        blob = await new Promise((resolve) => canvas.toBlob(resolve, preferJpeg ? 'image/png' : 'image/jpeg', 0.92));
      }
      if (!blob) throw new Error('縮小した画像を保存できませんでした。');
    } finally {
      canvas.width = 0;
      canvas.height = 0;
    }

    if (pageDisposed || signal?.aborted) {
      assertPageActive();
      throw signal.reason;
    }

    const objectUrl = URL.createObjectURL(blob);
    try {
      const resizedImg = await loadImageFromUrl(objectUrl, signal);
      if (pageDisposed || signal?.aborted) {
        URL.revokeObjectURL(objectUrl);
        assertPageActive();
        throw signal.reason;
      }
      return { img: resizedImg, origW, origH, wasDownscaled: true, objectUrl };
    } catch (err) {
      URL.revokeObjectURL(objectUrl);
      throw err;
    }
  }

  function loadImageFromUrl(src, signal) {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(signal.reason);
        return;
      }
      const img = new Image();
      img.decoding = 'async';
      const cleanup = () => {
        img.onload = null;
        img.onerror = null;
        signal?.removeEventListener('abort', cancel);
      };
      const cancel = () => {
        cleanup();
        img.removeAttribute('src');
        reject(signal.reason);
      };
      signal?.addEventListener('abort', cancel, { once: true });
      img.onload = () => {
        cleanup();
        resolve(img);
      };
      img.onerror = () => {
        cleanup();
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
    revokeObjectUrl();
    state.selectedSampleId = sample.id;
    updateSampleRadioUI();
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta, mimeType: 'image/jpeg' });
      if (pageDisposed) return;
      await runInferenceOnCurrentImage();
    } catch (err) {
      if (pageDisposed) return;
      reportError('画像読込エラー', err, '画像読込エラー');
      startPendingExternalLoad();
    }
  }

  async function handleUserFile(file, customMeta = null, signal, notify = true) {
    if (!file || pageDisposed || signal?.aborted) return { superseded: true };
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
      revokeObjectUrl();
      state.objectUrl = URL.createObjectURL(file);
      await loadSourceImage(state.objectUrl, {
        title: customMeta?.title || file.name,
        source: customMeta?.source || `ローカル画像（${(file.size / 1024).toFixed(1)} KB）`,
        mimeType: file.type,
      }, signal);
      if (pageDisposed) return { superseded: true };
      state.selectedSampleId = null;
      updateSampleRadioUI();
      if (kind !== 'file') {
        window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', { detail: { kind } }));
      }
      await runInferenceOnCurrentImage();
    } catch (err) {
      if (pageDisposed || signal?.aborted) return { superseded: true };
      reportError('画像読込エラー', err, '画像読込エラー');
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

  async function showInitialSample() {
    const sample = SAMPLES[0];
    el.backendNote.className = ENV.iosWebGpuTripped ? 'backend-note is-warning' : 'backend-note';
    const modeNote = ENV.iosWebGpuTripped ? `${IOS_WEBGPU_TRIPPED_REASON}。` :
      ENV.iosWebGpuEnabled ? '実験モードでは文字検出だけを WebGPU で試行します。' : '';
    el.backendNote.textContent = `${modeNote}モデルは初回推論時に読み込みます。 ${mobileBackendNote()}`;
    showOverlay('サンプル画像を読み込んでいます', sample.title);
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta, mimeType: 'image/jpeg' });
      if (pageDisposed) return;
      hideOverlay();
      el.rerunBtn.disabled = false;
      setStatus(ENV.iosWebGpuEnabled ? 'webgpu' : 'wasm', '待機中（推論時にモデル読込）');
      el.hoverInfo.textContent = 'サンプルを選択するか「再推論」を押すと推論を開始します（初回推論時にモデルを読み込みます）';
    } catch (err) {
      if (pageDisposed) return;
      reportError('画像読込エラー', err, '画像読込エラー');
    } finally {
      startPendingExternalLoad();
    }
  }

  window.addEventListener('pagehide', (event) => {
    if (event.persisted) return;
    pageDisposed = true;
    if (!pageAbortController.signal.aborted) {
      pageAbortController.abort(new DOMException('ページの終了に伴い処理を中止しました', 'AbortError'));
    }
    takePendingExternalLoad()?.resolve({ superseded: true });
    revokeObjectUrl();
    state.cachedPage = null;
    state.modelBytes.charGnn = null;
    state.modelBytes.colTf = null;
    for (const key of Object.keys(state.sessions)) {
      const session = state.sessions[key];
      state.sessions[key] = null;
      if (session) void releaseSession(session);
    }
    destroyWebGpuDevice();
  });
  window.addEventListener('error', (event) => {
    if (event.message) reportError('実行時エラー', event.error || event.message);
  });
  window.addEventListener('unhandledrejection', (event) => {
    if (event.reason?.name === 'AbortError') return;
    reportError('実行時エラー', event.reason);
  });

  buildSampleList();
  bindEvents();
  if (ENV.isMobile) showInitialSample();
  else selectSample(SAMPLES[0]);
})();
