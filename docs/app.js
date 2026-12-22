/**
 * kuzushiji-det-gnn Browser Character Detection + 2-Tier GNN Reading-Order Demo
 *
 * Pipeline:
 *   Stage 1 (ONNX): ConvNeXt-Small + FPN P2 + CenterNet-P2 -> hm_logits, wh, off, feat (P2)
 *   JS Glue:              CenterNet peak decode & NMS (at MIN_SLIDER_THRESH=0.10), exact RoIAlign (3x3),
 *                         immediate P2 release, k-NN (k=12) graph construction
 *   Stage 2 (ONNX FP32):  roi_extractor.proj + 3-layer 4-head Char GATv2 -> char_h, next_logits
 *   JS Glue:              decode_char_chains + column geometric features
 *   Stage 3 (ONNX FP32):  ColumnPooling + 2-layer 4-head Column Graph Transformer -> col_trans_logits, col_order_a
 *   JS Glue:              BigInt beam search (beam_width=8) -> full page reading order
 *
 * デスクトップは ONNX Runtime Web の WebGPU を優先し、失敗時は WASM（CPU）へ退避します。
 * iOS / iPadOS は FP16 3 分割 Stage 1 と WGSL RoIAlign を WebGPU で試行し、Stage 2/3 は WASM で実行します。
 * Android は従来どおり初回推論時にだけ TensorFlow.js 4.22.0 の WebGL 2 バックエンドを試行します。
 * WebGL の危険操作は WebGPU とは別名前空間の永続クラッシュ検知記録（localStorage）で保護します。
 * Graceful degradation: if reading-order sessions fail, detection-only boxes remain fully functional.
 */
(async () => {
  'use strict';

  const MODEL_URLS = {
    det: './model/kuzushiji_det_w8_dq.onnx',
    detEnc1: './model/kuzushiji_det_enc1_fp16.onnx',
    detEnc2: './model/kuzushiji_det_enc2_fp16.onnx',
    detHead: './model/kuzushiji_det_fpn_head_fp16.onnx',
    charGnn: './model/kuzushiji_char_gnn.onnx',
    colTf: './model/kuzushiji_col_tf.onnx',
  };
  const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.32.0-dev.20261110-53934832d/dist/';
  const ORT_SHA256 = {
    'ort.webgpu.min.js': 'qYcXq6EHNkuHhi763YlT22z+sryman6EWR6GuOykqoA=',
    'ort.wasm.min.js': 'u7GNxfApPb+AHnKwVsy3QaHfK1P8C5uwUGhPgX4Bs0s=',
    'ort-wasm-simd-threaded.asyncify.mjs': 'hFNGbC3qmOPJbAXt748jczYtYFEc+U5P/yuII/jOZe8=',
    'ort-wasm-simd-threaded.asyncify.wasm': 'StplHzzfh/7pC7m98zkguSAQ/1PwhtDa2MII2au8WLg=',
    'ort-wasm-simd-threaded.mjs': 'o54XulwMMl8gvsC4NU5n3GDNcV3UC0scZsUIJO46Bvg=',
    'ort-wasm-simd-threaded.wasm': 'nEk6mwF5dPEG4x4f7LF4fBFo/gcPZzzsE814Pw8O1To=',
  };
  const MODEL_SHA256 = {
    [MODEL_URLS.det]: '405fe643f895888f08f0576b883d005a65152600b1753f7b4e1c9d9ea3bda4ac',
    [MODEL_URLS.detEnc1]: '1ff13d112ae966fc2c895c41a2aba42dbd5aed1a308f05698d0ac9f95f5c5ab7',
    [MODEL_URLS.detEnc2]: '0ec61bb7f434b2064e2eede00ec64630b62755d61f60e6af5dc6dc132877fb7c',
    [MODEL_URLS.detHead]: '20abe6d506fb1194f1aec11b30aaf4f28dbd0dad385ceb73a669c1ebb636901a',
    [MODEL_URLS.charGnn]: '3dbe3990f8352cbd6ebe28624f203a68573980542afb04599b24a5d7fe743f7c',
    [MODEL_URLS.colTf]: '901f0efb850fdf7e1833bb0f810056d0c4f91cdb4016ff8f970648cb3de96771',
  };

  // Exact training/inference constants from kuzushiji_det_gnn
  const LONG_SIDE = 1536;
  const MAX_IMAGE_LONG_SIDE = 1536;
  const MAX_MOBILE_PIXELS = 1280 * 960;
  const MAX_GPU_BUFFER_BYTES = 512 * 1024 * 1024;
  const GUARD_STALE_MS = 15_000;
  const PINNED_STATUS = 'WASM 固定（前回 GPU 停止・「閾値・表示・状態」で再試行可）';
  const MOBILE_WEBGPU_DISABLED_REASON = 'モバイル環境では安定性のため WebGPU を使用しません（WebGL 2 または WASM で実行します）';

  // モバイル専用: TensorFlow.js + WebGL 2（初回推論時にだけ読み込みます）
  const TFJS_VERSION = '4.22.0';
  const TFJS_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
  const TFJS_MODEL_DIRS = {
    det: './model/tfjs/det/',
    charGnn: './model/tfjs/char_gnn/',
    colTf: './model/tfjs/col_tf/',
  };
  /** 論理名で引く入出力。出力ノード名は model.json の signature から解決します。 */
  const WEBGL_IO = {
    det: { inputs: { images: 'float32' }, outputs: ['hm_logits', 'wh', 'off', 'feat'] },
    charGnn: {
      inputs: { roi_pooled: 'float32', node_geo: 'float32', knn_idx: 'int32', knn_valid_f: 'float32', edge_attr: 'float32' },
      outputs: ['char_h', 'next_logits'],
    },
    colTf: {
      inputs: {
        char_h: 'float32', member_mask_f: 'float32', col_start_idx: 'int32', col_end_idx: 'int32',
        col_geo: 'float32', pair_feat: 'float32', trans_keep_mask: 'float32',
      },
      outputs: ['col_trans_logits', 'col_order_a'],
    },
  };
  const WEBGL_MIN_TEXTURE_SIZE = 8192;
  const WEBGL_GUARD_KEY = 'kuzushiji_webgl_guard_v1';
  const WEBGL_PIN_PREFIX = 'kuzushiji_webgl_pin_';
  const WEBGL_INFLIGHT_PREFIX = 'kuzushiji_webgl_inflight_';
  const WEBGL_DONE_PREFIX = 'kuzushiji_webgl_done_';
  const WEBGL_TAB_ID_KEY = 'kuzushiji_webgl_tab_id_v1';
  const WEBGL_LOCK_NAME = 'kuzushiji-webgl-operation';
  const WEBGL_LOCK_UNAVAILABLE_REASON = 'このブラウザーではタブ間の排他を確認できないため WASM で実行します';
  const WEBGL_HEARTBEAT_MS = 4_000;
  const WEBGL_PINNED_NOTE = 'WASM 固定: 前回の WebGL 操作中にタブが異常終了したと判断しました。「WebGL を再試行」から解除できます。';
  const webGlPinNote = (reason) => reason === 'disarm_failed'
    ? 'WASM 固定: WebGL 操作の終了をストレージに記録できませんでした。「WebGL を再試行」から解除できます。'
    : WEBGL_PINNED_NOTE;
  const WEBGL_STORAGE_BLOCKED_REASON = '端末ストレージへクラッシュ検知記録を保存・確認できないため、WebGL を使わず WASM（CPU）で実行します。端末の日時とストレージ設定を確認してから再読み込みしてください';
  const WEBGL_UNSAVED_REASON = '保護記録を保存できませんでした。このページでのみ WebGL を停止し、WASM（CPU）で実行します';
  const WEBGL_OTHER_TAB_REASON = '別タブで WebGL を実行中のため、このタブでは一時的に WASM で実行します';
  const WEBGL_CONTEXT_LOST_REASON = 'WebGL コンテキストを喪失したため、以後は WASM（CPU）で実行します';
  const URL_FORCED_WASM_REASON = 'URL の指定により WASM（CPU）で実行します';
  const IOS_WASM_REASON = 'iOS・iPadOS の WebGPU 未対応または安全フォールバックで WASM（CPU）を使用します';
  const MOBILE_WEBGL_NOTE = 'WebGL 2（TensorFlow.js）で実行します。WebGL を利用できない場合は WASM（CPU）へ自動で切り替えます。';
  const IOS_WEBGPU_PIN_KEY = 'kuzushiji_ios_webgpu_pin_v1';
  const IOS_WEBGPU_INFLIGHT_KEY = 'kuzushiji_ios_webgpu_inflight_v1';
  const IOS_WEBGPU_DONE_KEY = 'kuzushiji_ios_webgpu_done_v1';
  const IOS_WEBGPU_LOCK_NAME = 'kuzushiji_ios_webgpu_lock_v1';
  const IOS_WEBGPU_PINNED_NOTE = '前回の iOS WebGPU 処理が中断されたため、安全な WASM モードで動作しています';
  const IOS_WEBGPU_OTHER_TAB_REASON = '別タブで iOS WebGPU を実行中のため、このタブでは一時的に WASM で実行します';
  const IOS_WEBGPU_LOCK_UNAVAILABLE_REASON = 'このブラウザーではタブ間の排他を確認できないため WASM で実行します';
  const IOS_WEBGPU_MIN_BUFFER_BYTES = 128 * 1024 * 1024;
  const IOS_WEBGPU_MAX_BUFFER_BYTES = 256 * 1024 * 1024;
  const IOS_WEBGPU_MAX_ROIS = 1280;
  /** @typedef {'det' | 'charGnn' | 'colTf'} Stage */
  /** @typedef {'localStorage' | 'sessionStorage'} GuardStorageName */
  /** @typedef {{status: 'inflight' | 'ok' | 'pinned_wasm' | 'cleared', stage?: Stage | 'probe' | 'backend', tabId?: string, opId?: string, pinId?: string, ts?: number, prevOk?: boolean, reason?: string}} GuardRecord */
  /** @typedef {{type: 'float32' | 'int32', data: Float32Array | Int32Array, dims: number[]}} CpuInput */
  /** @typedef {{opId: string, stage: Stage | 'probe' | 'backend'}} WebGlGuardOp */
  const STAGE_LABELS = { det: '検出', charGnn: '文字 GNN', colTf: '列 TF' };
  /** @type {Stage[]} */
  const STAGES = ['det', 'charGnn', 'colTf'];
  const compactLandscapeQuery = typeof window.matchMedia === 'function' ? window.matchMedia('(max-height: 540px)') : null;
  let WEBGL_TAB_ID = '';
  /** @type {WebGlGuardOp | null} */
  let activeWebGlOp = null;
  const ua = navigator.userAgent;
  const isIOS = /iPad|iPhone|iPod/i.test(ua) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isMobile = isIOS || navigator.userAgentData?.mobile === true ||
    /Android|Mobile|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua);
  let ingressReady = false;

  /**
   * モバイル WebGL 実行系の状態。generation はコンテキスト喪失・ページ離脱で進め、
   * 古い非同期処理の結果を破棄するために使います。
   */
  const webGl = {
    generation: 0,
    /** @type {Promise<void> | null} */
    initPromise: null,
    ready: false,
    failureReason: '',
    stageBlocked: { det: '', charGnn: '', colTf: '' },
    pinned: false,
    pinId: '',
    pinTs: 0,
    pinNote: '',
    /** @type {ReturnType<typeof probeWebGl2> | null} */
    probe: null,
    /** @type {{version: number, maxTextureSize: number, renderFloat32: boolean, vendor: string, renderer: string} | null} */
    context: null,
    /** @type {WebGL2RenderingContext | null} */
    gl: null,
    /** @type {HTMLCanvasElement | OffscreenCanvas | null} */
    canvas: null,
    /** @type {(() => object) | null} */
    backendFactory: null,
  };

  const iosWebGpu = {
    pinned: false,
    pinReason: '',
    /** @type {GPUDevice | null} */
    device: null,
    /** @type {{enc1: object | null, enc2: object | null, head: object | null}} */
    sessions: { enc1: null, enc2: null, head: null },
    /** @type {Promise<void> | null} */
    lockPromise: null,
    /** @type {Promise<unknown> | null} */
    lostPromise: null,
    roiPipeline: null,
    lockReason: '',
  };

  function makeUniqueId() {
    return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  }

  function inspectIosWebGpuGuard() {
    try {
      const pin = localStorage.getItem(IOS_WEBGPU_PIN_KEY);
      const inflight = localStorage.getItem(IOS_WEBGPU_INFLIGHT_KEY);
      if (inflight) {
        localStorage.setItem(IOS_WEBGPU_PIN_KEY, 'wasm');
        return { pinned: true, reason: IOS_WEBGPU_PINNED_NOTE, inflight: true };
      }
      if (pin === 'wasm') return { pinned: true, reason: IOS_WEBGPU_PINNED_NOTE, inflight: false };
      if (navigator.locks) return { pinned: false, reason: '', inflight: false };
      return { pinned: false, reason: IOS_WEBGPU_LOCK_UNAVAILABLE_REASON, inflight: false };
    } catch {
      return { pinned: true, reason: IOS_WEBGPU_PINNED_NOTE, inflight: false };
    }
  }

  function writeIosWebGpuInflight(stage) {
    const record = JSON.stringify({ ts: Date.now(), stage });
    localStorage.setItem(IOS_WEBGPU_INFLIGHT_KEY, record);
    sessionStorage.setItem(IOS_WEBGPU_INFLIGHT_KEY, record);
  }

  function clearIosWebGpuInflight() {
    try {
      localStorage.removeItem(IOS_WEBGPU_INFLIGHT_KEY);
    } catch {
      // pagehide 中に storage が blocked でも離脱処理を中断しない。
    }
    try {
      sessionStorage.removeItem(IOS_WEBGPU_INFLIGHT_KEY);
    } catch {
      // localStorage と独立して sessionStorage の拒否も吸収する。
    }
  }

  function pinIosWebGpuWasm(reason) {
    try {
      localStorage.setItem(IOS_WEBGPU_PIN_KEY, 'wasm');
      localStorage.setItem(IOS_WEBGPU_DONE_KEY, JSON.stringify({ ts: Date.now(), reason }));
      clearIosWebGpuInflight();
    } catch {
      // 永続化不能時も現在のページだけは WASM へ切り替える。
    }
    iosWebGpu.pinned = true;
    iosWebGpu.pinReason = reason || IOS_WEBGPU_PINNED_NOTE;
    if (el?.webgpuRetryBtn) el.webgpuRetryBtn.hidden = false;
  }

  function isAbortError(error) {
    return error?.name === 'AbortError' || error?.code === 20 ||
      /abort|中止|ページ.*離れ/i.test(errorMessage(error));
  }

  function isDownloadError(error) {
    return error?.name === 'DownloadError' || error?.downloadError === true ||
      /HTTP \d+|fetch|(?:モデル|model).*(?:取得|download|読み込み).*(?:失敗|エラー|error|タイムアウト)|(?:通信|ネットワーク).*(?:失敗|エラー|タイムアウト)|SHA-256 検証/i.test(errorMessage(error));
  }

  function retryIosWebGpuFromPin() {
    try {
      localStorage.removeItem(IOS_WEBGPU_PIN_KEY);
      localStorage.removeItem(IOS_WEBGPU_INFLIGHT_KEY);
      sessionStorage.removeItem(IOS_WEBGPU_INFLIGHT_KEY);
      localStorage.removeItem(IOS_WEBGPU_DONE_KEY);
    } catch {
      el.backendNote.textContent = 'WebGPU 固定を解除できませんでした。ストレージ設定を確認してください。';
      return;
    }
    const url = new URL(window.location.href);
    url.searchParams.delete('wasm');
    url.searchParams.delete('webgpu');
    window.location.replace(url.href);
  }

  async function detectRuntimeEnv() {
    const params = new URLSearchParams(window.location.search);
    const forceWasmParam = params.get('webgpu') === '0' || params.get('wasm') === '1' ||
      (isMobile && params.get('webgl') === '0');
    const webGlParam = params.get('webgl') === '1';
    const requestedIosResolution = params.get('ios_res');
    const iosResolution = isIOS && (requestedIosResolution === '1024' || requestedIosResolution === '1280')
      ? Number(requestedIosResolution) : 1280;
    const iosGuard = isIOS && !forceWasmParam && !webGlParam ? inspectIosWebGpuGuard() : {
      pinned: false, reason: '', inflight: false,
    };
    const iosWasmDefault = isIOS && !forceWasmParam && !webGlParam && iosGuard.pinned;
    const iosWebgpuDefault = isIOS && !forceWasmParam && !webGlParam && !iosGuard.pinned && !iosGuard.reason;
    const allowWebGpu = !forceWasmParam && (!isMobile || iosWebgpuDefault);
    const webGpuDisabledReason = forceWasmParam ? URL_FORCED_WASM_REASON : '';
    // 通常の iOS 起動では WebGL 用のロックや保護記録に触れない。明示指定時は全保護を適用する。
    const webGlGuard = isMobile && (!isIOS || webGlParam)
      ? await initWebGlGuard(forceWasmParam)
      : { pinned: false, pinId: '', pinTs: 0, storageBlocked: false, reason: '' };
    let wasmNumThreads = 1;
    if (!isIOS && self.crossOriginIsolated) {
      if (!isMobile) wasmNumThreads = Math.min(4, navigator.hardwareConcurrency || 4);
      else if ((navigator.deviceMemory || 4) >= 6) wasmNumThreads = Math.min(2, navigator.hardwareConcurrency || 2);
    }
    return {
      isIOS,
      isMobile,
      detLongSide: isMobile ? (isIOS ? iosResolution : 1280) : LONG_SIDE,
      maxMobilePixels: isMobile ? (isIOS ? iosResolution * Math.round(iosResolution * 0.75) : MAX_MOBILE_PIXELS) : MAX_MOBILE_PIXELS,
      iosResolution,
      allowWebGpu,
      forceWasmParam,
      iosWasmDefault,
      iosWebgpuDefault,
      iosWebgpuPinnedWasm: iosGuard.pinned,
      iosWebgpuPinReason: iosGuard.reason,
      // 以前の診断を読むクライアントのため、無効な旧設定も値だけ残す。
      webGpuPinnedWasm: false,
      webGpuPinnedId: '',
      webGpuPinnedTs: 0,
      webGpuStorageBlocked: false,
      webGpuDisabledReason,
      allowWebGl: isMobile && (!isIOS || webGlParam) && !webGlGuard.reason,
      webGlPinnedWasm: webGlGuard.pinned,
      webGlPinnedId: webGlGuard.pinId,
      webGlPinnedTs: webGlGuard.pinTs,
      webGlStorageBlocked: webGlGuard.storageBlocked,
      webGlDisabledReason: webGlGuard.reason,
      tfjsUrl: TFJS_URL,
      ortBundle: allowWebGpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js',
      wasmNumThreads,
    };
  }

  /**
   * 起動時に WebGL 用の永続クラッシュ検知記録（localStorage のみ）を評価します。
   * WebGL コンテキスト・TF.js・通信には一切触れません。URL で WASM を強制した場合は記録を変更しません。
   * @param {boolean} forceWasmParam
   */
  async function initWebGlGuard(forceWasmParam) {
    if (forceWasmParam) return inspectWebGlGuard(URL_FORCED_WASM_REASON);
    WEBGL_TAB_ID = initTabId(WEBGL_TAB_ID_KEY, 'kuzushijiWebGlTabId').tabId || makeUniqueId();
    try {
      if (navigator.locks) {
        return await navigator.locks.request(WEBGL_LOCK_NAME, { mode: 'exclusive', ifAvailable: true },
          (lock) => inspectWebGlGuard(lock ? '' : WEBGL_OTHER_TAB_REASON));
      }
    } catch {
      // ブラウザーが排他要求を拒否した場合も永続印には触れません。
    }
    return inspectWebGlGuard(WEBGL_LOCK_UNAVAILABLE_REASON);
  }

  /** @param {string} readOnlyReason 空文字の場合だけ、推論と同じ排他ロック下で永続印を更新できます。 */
  function inspectWebGlGuard(readOnlyReason) {
    const base = { pinned: false, pinId: '', pinTs: 0, storageBlocked: false, reason: '' };
    const { ok, record: mainRecord } = readWebGlPin();
    if (mainRecord?.status === 'pinned_wasm') {
      return { ...base, pinned: true, pinId: mainRecord.pinId || '', pinTs: mainRecord.ts || 0, reason: webGlPinNote(mainRecord.reason) };
    }
    if (readOnlyReason) return { ...base, reason: readOnlyReason };
    const blocked = { ...base, storageBlocked: true, reason: WEBGL_STORAGE_BLOCKED_REASON };
    const testKey = `${WEBGL_GUARD_KEY}_test`;
    if (!ok || !writeLocalVerified(testKey, { status: 'cleared', ts: Date.now() }) || !removeLocalVerified(testKey)) {
      return blocked;
    }
    const inflights = collectWebGlInflights();
    if (!inflights.ok) return blocked;
    const now = Date.now();
    // 自タブの未解除印・所有者不明の印・期限切れの孤立印は、前回の WebGL 操作中の異常終了とみなします。
    const crashed = inflights.entries.filter((e) =>
      !e.record.tabId || e.record.tabId === WEBGL_TAB_ID || now - (e.record.ts || 0) >= GUARD_STALE_MS
    );
    if (crashed.length > 0) {
      const pin = persistWebGlPin(crashed[0].record.stage || 'det', 'crash');
      if (!pin.saved) return { ...blocked, reason: WEBGL_UNSAVED_REASON };
      for (const item of crashed) {
        removeStorageKey('localStorage', item.key);
        removeStorageKey('localStorage', `${WEBGL_DONE_PREFIX}${item.record.opId}`);
      }
      return { ...base, pinned: true, pinId: pin.pinId, pinTs: pin.ts, reason: WEBGL_PINNED_NOTE };
    }
    pruneWebGlDoneRecords();
    if (inflights.entries.length > 0) return { ...base, reason: WEBGL_OTHER_TAB_REASON };
    return base;
  }

  /**
   * @param {string} key
   * @param {GuardRecord} record
   */
  function writeLocalVerified(key, record) {
    if (!writeKeyToStorage('localStorage', key, record)) return false;
    const res = readKeyDetailed('localStorage', key);
    return res.ok && res.value === JSON.stringify(record);
  }

  /** @param {string} key */
  function removeLocalVerified(key) {
    const removed = removeStorageKey('localStorage', key);
    const after = readKeyDetailed('localStorage', key);
    return removed && after.ok && after.value === null;
  }

  /** 完了証明（done）が残っていない WebGL の実行中印を列挙します。 */
  function collectWebGlInflights() {
    const inflight = listStorageEntriesByPrefix('localStorage', WEBGL_INFLIGHT_PREFIX);
    const done = listStorageEntriesByPrefix('localStorage', WEBGL_DONE_PREFIX);
    const completed = new Map(done.entries.map(({ record }) => [record.opId, record.ts]));
    const pending = inflight.entries.filter(({ record }) => !completed.has(record.opId));
    const valid = inflight.entries.every(({ record }) => !completed.has(record.opId) || completed.get(record.opId) >= record.ts);
    return { ok: inflight.ok && done.ok && valid, entries: pending };
  }

  function pruneWebGlDoneRecords() {
    const done = listStorageEntriesByPrefix('localStorage', WEBGL_DONE_PREFIX);
    if (!done.ok) return;
    for (const item of done.entries) {
      if (removeLocalVerified(`${WEBGL_INFLIGHT_PREFIX}${item.record.opId}`)) removeStorageKey('localStorage', item.key);
    }
  }

  /**
   * @param {Stage | 'probe' | 'backend'} stage
   * @param {string} reason
   */
  function persistWebGlPin(stage, reason) {
    /** @type {GuardRecord} */
    const record = { status: 'pinned_wasm', pinId: makeUniqueId(), stage, ts: Date.now(), reason };
    return { pinId: record.pinId, ts: record.ts, saved: writeLocalVerified(`${WEBGL_PIN_PREFIX}${record.pinId}`, record) };
  }

  function readWebGlPin() {
    const pins = listStorageEntriesByPrefix('localStorage', WEBGL_PIN_PREFIX);
    if (!pins.ok) return { ok: false, record: null };
    const latest = pins.entries.sort((a, b) => b.record.ts - a.record.ts)[0];
    if (latest) return { ok: true, record: latest.record };
    // 固定キーだけが書けなかった場合は、完了証明に明記した停止理由を引き継ぐ。
    const done = listStorageEntriesByPrefix('localStorage', WEBGL_DONE_PREFIX);
    if (!done.ok) return { ok: false, record: null };
    const stopped = done.entries.find(({ record }) => record.reason === 'disarm_failed');
    if (stopped) {
      const proof = stopped.record;
      return { ok: true, proof, record: { ...proof, status: 'pinned_wasm', pinId: proof.opId } };
    }
    const legacy = readKeyDetailed('localStorage', WEBGL_GUARD_KEY);
    if (!legacy.ok || legacy.value === null) return { ok: legacy.ok, record: null };
    let record;
    try {
      record = JSON.parse(legacy.value);
    } catch {
      return { ok: false, record: null };
    }
    if (record?.status === 'ok' || record?.status === 'cleared') return { ok: true, record: null };
    if (record?.status !== 'pinned_wasm' || !validTimestamp(record.ts)) return { ok: false, record: null };
    // 共通キーそのものは書き換えず、表示した世代だけを解除する。
    const cleared = readKeyDetailed('localStorage', `${WEBGL_GUARD_KEY}_cleared`);
    return { ok: cleared.ok, record: cleared.value === legacy.value ? null : record, legacy: legacy.value };
  }

  function retryWebGlFromPin() {
    const current = readWebGlPin();
    const record = current.record;
    const matches = record && (record.pinId || '') === webGl.pinId && record.ts === webGl.pinTs;
    let cleared = false;
    if (current.ok && matches) {
      if (current.legacy) {
        // 旧記録は空白も含めて照合する。他世代の固定には触れない。
        const key = `${WEBGL_GUARD_KEY}_cleared`;
        try {
          localStorage.setItem(key, current.legacy);
          cleared = localStorage.getItem(key) === current.legacy;
        } catch {
          cleared = false;
        }
      } else if (current.proof) {
        const { opId, ts } = current.proof;
        cleared = writeLocalVerified(`${WEBGL_DONE_PREFIX}${opId}`, { status: 'cleared', opId, ts });
      } else cleared = removeLocalVerified(`${WEBGL_PIN_PREFIX}${webGl.pinId}`);
    } else if (current.ok) {
      // 別タブが後から固定した場合も、この画面で見た世代だけを解除して再評価する。
      const observed = listStorageEntriesByPrefix('localStorage', WEBGL_PIN_PREFIX);
      const own = observed.entries.find(({ record: pin }) => pin.pinId === webGl.pinId);
      cleared = observed.ok && (!own || (own.record.ts === webGl.pinTs && removeLocalVerified(own.key)));
    }
    if (!cleared) {
      el.backendNote.textContent = '固定の解除をストレージで確認できませんでした。WASM 固定を維持します。';
      return;
    }
    const url = new URL(window.location.href);
    if (url.searchParams.get('webgl') === '0') url.searchParams.delete('webgl');
    if (url.searchParams.get('webgpu') === '0') url.searchParams.delete('webgpu');
    if (url.searchParams.get('wasm') === '1') url.searchParams.delete('wasm');
    if (isIOS) url.searchParams.set('webgl', '1');
    if (url.href !== window.location.href) window.location.replace(url.href);
    else window.location.reload();
  }

  /**
   * 自タブが所有する実行中印だけを解除します。削除を確認できなければ完了証明を残して false を返します。
   * @param {WebGlGuardOp} op
   */
  function disarmWebGlOp(op) {
    const key = `${WEBGL_INFLIGHT_PREFIX}${op.opId}`;
    const before = readKeyDetailed('localStorage', key);
    if (before.ok && (before.value === null || removeLocalVerified(key))) return true;
    return false;
  }

  /** @param {WebGlGuardOp} op */
  function finishWebGlOp(op) {
    activeWebGlOp = null;
    if (disarmWebGlOp(op)) return true;
    const pin = persistWebGlPin(op.stage, 'disarm_failed');
    /** @type {GuardRecord} */
    const proof = { status: 'cleared', opId: op.opId, ts: Date.now() };
    if (!pin.saved) proof.reason = 'disarm_failed';
    const proved = writeLocalVerified(`${WEBGL_DONE_PREFIX}${op.opId}`, proof);
    if (!pin.saved && !proved) {
      webGl.failureReason = WEBGL_UNSAVED_REASON;
    } else {
      Object.assign(webGl, { pinned: true, pinId: pin.saved ? pin.pinId : op.opId,
        pinTs: pin.saved ? pin.ts : proof.ts, pinNote: webGlPinNote('disarm_failed') });
    }
    return false;
  }

  /**
   * WebGL の危険操作（プローブ・バックエンド初期化・モデルのデコード・各段推論と読み戻し）を
   * 永続 localStorage の実行中印で保護します。書込みと再読取りを確認できなければ開始しません。
   * @template T
   * @param {Stage | 'probe' | 'backend'} stage
   * @param {AbortSignal} signal
   * @param {() => Promise<T>} operation
   * @param {((result: T) => void) | null} onDisarmFailure
   * @returns {Promise<T>}
   */
  async function withWebGlGuard(stage, signal, operation, onDisarmFailure = null) {
    const refuse = (reason) => {
      failWebGl(reason);
      return new Error(reason);
    };
    checkAbort(signal);
    if (!navigator.locks) throw refuse(WEBGL_LOCK_UNAVAILABLE_REASON);
    return navigator.locks.request(WEBGL_LOCK_NAME, { mode: 'exclusive', ifAvailable: true }, (lock) => {
      checkAbort(signal);
      if (!lock) throw refuse(WEBGL_OTHER_TAB_REASON);
      return runLocked();
    });

    async function runLocked() {
      const { ok, record: pin } = readWebGlPin();
      if (!ok) throw refuse(WEBGL_STORAGE_BLOCKED_REASON);
      if (pin?.status === 'pinned_wasm') {
        Object.assign(webGl, { pinned: true, pinId: pin.pinId || '', pinTs: pin.ts || 0, pinNote: webGlPinNote(pin.reason) });
        throw refuse(webGl.pinNote);
      }
      const others = collectWebGlInflights();
      if (!others.ok) throw refuse(WEBGL_STORAGE_BLOCKED_REASON);
      if (others.entries.length > 0) throw refuse(WEBGL_OTHER_TAB_REASON);

      /** @type {WebGlGuardOp} */
      const op = { opId: makeUniqueId(), stage };
      const key = `${WEBGL_INFLIGHT_PREFIX}${op.opId}`;
      /** @type {GuardRecord} */
      const record = { status: 'inflight', stage, tabId: WEBGL_TAB_ID, opId: op.opId, ts: Date.now() };
      if (!writeLocalVerified(key, record)) {
        removeStorageKey('localStorage', key);
        throw refuse(WEBGL_STORAGE_BLOCKED_REASON);
      }
      activeWebGlOp = op;
      // 長い読込・推論の間も、生存中のタブの印が期限切れ（＝異常終了）と誤判定されないよう更新します。
      const heartbeat = setInterval(() => {
        if (activeWebGlOp === op) writeKeyToStorage('localStorage', key, { ...record, ts: Date.now() });
      }, WEBGL_HEARTBEAT_MS);
      let succeeded = false;
      let result;
      try {
        result = await operation();
        succeeded = true;
      } finally {
        clearInterval(heartbeat);
        if (activeWebGlOp === op && !finishWebGlOp(op)) {
          if (succeeded) onDisarmFailure?.(result);
          throw refuse(webGl.failureReason || WEBGL_STORAGE_BLOCKED_REASON);
        }
      }
      return result;
    }
  }

  function initTabId(storageKey, stateKey) {
    const freshId = makeUniqueId();
    let existing = '';
    try {
      existing = window.sessionStorage.getItem(storageKey) || '';
    } catch {
      return { tabId: '', clonedFromTabId: '' };
    }
    const navEntry = performance.getEntriesByType?.('navigation')?.[0];
    const navType = navEntry?.type || '';
    let historyTabId = '';
    try {
      historyTabId = window.history.state?.[stateKey] || '';
    } catch {
      historyTabId = '';
    }
    // window.open() clones sessionStorage from the still-alive opener tab into a brand-new history entry.
    // Assign a distinct tabId in that case so the new tab does not misidentify the opener's live op as a crash.
    const isClonedOpenerTab = Boolean(
      existing && window.opener && historyTabId !== existing && navType !== 'reload' && navType !== 'back_forward'
    );
    const id = (!existing || isClonedOpenerTab) ? freshId : existing;
    try {
      window.sessionStorage.setItem(storageKey, id);
    } catch {
      return { tabId: '', clonedFromTabId: '' };
    }
    try {
      const prevState = window.history.state && typeof window.history.state === 'object' ? window.history.state : {};
      if (prevState[stateKey] !== id) {
        window.history.replaceState({ ...prevState, [stateKey]: id }, '');
      }
    } catch {
      // Ignore history.replaceState restrictions (e.g. opaque/sandboxed origins)
    }
    return { tabId: id, clonedFromTabId: isClonedOpenerTab ? existing : '' };
  }

  /**
   * Distinguishes key-not-found ({ ok: true, value: null }) from storage read exception ({ ok: false, value: null }).
   * @param {GuardStorageName} name
   * @param {string} key
   */
  function readKeyDetailed(name, key) {
    try {
      const storage = window[name];
      if (!storage) return { ok: false, value: null };
      return { ok: true, value: storage.getItem(key) };
    } catch {
      return { ok: false, value: null };
    }
  }

  function validTimestamp(ts) {
    return Number.isSafeInteger(ts) && ts > 0 && ts <= Date.now();
  }

  // 壊れたキーを「記録なし」と扱ったり、他の操作の完了証明に使ったりしない。
  function validWebGlRecord(prefix, id, record) {
    if (!id || !validTimestamp(record?.ts)) return false;
    if (prefix === WEBGL_DONE_PREFIX) {
      return record.status === 'cleared' && record.opId === id &&
        (record.reason === undefined || record.reason === 'disarm_failed');
    }
    if (![...STAGES, 'probe', 'backend'].includes(record.stage)) return false;
    if (prefix === WEBGL_PIN_PREFIX) return record.status === 'pinned_wasm' && record.pinId === id;
    return prefix === WEBGL_INFLIGHT_PREFIX && record.status === 'inflight' && record.opId === id &&
      (record.tabId === undefined || typeof record.tabId === 'string');
  }

  /**
   * @param {GuardStorageName} name
   * @param {string} prefix
   */
  function listStorageEntriesByPrefix(name, prefix) {
    const entries = [];
    try {
      const storage = window[name];
      if (!storage) return { ok: false, entries };
      const len = storage.length;
      for (let i = 0; i < len; i++) {
        const key = storage.key(i);
        if (!key || !key.startsWith(prefix)) continue;
        const res = readKeyDetailed(name, key);
        if (!res.ok) return { ok: false, entries };
        const record = JSON.parse(res.value);
        if (!validWebGlRecord(prefix, key.slice(prefix.length), record)) return { ok: false, entries };
        entries.push({ key, record });
      }
      return { ok: true, entries };
    } catch {
      return { ok: false, entries };
    }
  }

  /**
   * @param {GuardStorageName} name
   * @param {string} key
   * @param {GuardRecord | null} record
   */
  function writeKeyToStorage(name, key, record) {
    try {
      const storage = window[name];
      if (!storage) return false;
      if (record) storage.setItem(key, JSON.stringify(record));
      else storage.removeItem(key);
      return true;
    } catch {
      return false;
    }
  }

  function removeStorageKey(name, key) {
    try {
      window[name].removeItem(key);
      return true;
    } catch {
      return false;
    }
  }

  const PAD_DIVISOR = 32;
  const DET_STRIDE = 4;
  const DET_MAX_OBJS = 1280;
  const DET_NMS_IOU = 0.45;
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
    webgpuRetryBtn: document.getElementById('webgpuRetryBtn'),
    imageError: document.getElementById('imageError'),
    waitingInput: document.getElementById('waitingInput'),
    recovery: document.getElementById('recovery'),
    cancelImage: document.getElementById('cancelImage'),
    showPrevious: document.getElementById('showPreviousResult'),
    webglRetryBtn: document.getElementById('webglRetryBtn'),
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
  const DEFAULT_SCORE_THRESH = Number(el.threshSlider.defaultValue);
  const MIN_SLIDER_THRESH = Number(el.threshSlider.min);
  const MAX_SLIDER_THRESH = Number(el.threshSlider.max);
  const ticks = document.querySelectorAll('.slider-ticks span');
  ticks[0].textContent = MIN_SLIDER_THRESH.toFixed(2);
  ticks[1].textContent = `${DEFAULT_SCORE_THRESH.toFixed(2)}（推奨）`;
  ticks[2].textContent = MAX_SLIDER_THRESH.toFixed(2);

  // Application state
  const state = {
    sessions: { det: null, charGnn: null, colTf: null },
    modelBytes: { charGnn: null, colTf: null },
    loadedOrtBundle: null,
    backends: { det: null, charGnn: null, colTf: null },
    fallbackReasons: { det: '', charGnn: '', colTf: '' },
    sessionPromises: { det: null, charGnn: null, colTf: null },
    readingOrderAvailable: Boolean(RO),
    readingOrderError: RO ? '' : 'reading_order.js が読み込まれていません',
    isRunning: false,
    roRunning: false,
    hasError: false,
    /** @type {number | null} */
    pendingRoThresh: null,
    appliedThresh: DEFAULT_SCORE_THRESH,
    retryDetectionOnInput: false,
    desiredThresh: DEFAULT_SCORE_THRESH,
    /** @type {string | null} */
    selectedSampleId: null,
    imageId: 0,
    operationId: 0,
    /** @type {{backends: Record<Stage, string | null>, fallbackReasons: Record<Stage, string>} | null} */
    result: null,
    currentImage: null,
    /** @type {ImageMeta | null} */
    currentMeta: null,
    // Cached per-image post-Stage1 result (P2 feat already disposed after extracting allRoiPooled)
    cachedPage: null, // { allCandidates, allRoiPooled, newW, newH, padW, padH, origW, origH, scale, detInferMs, preprocessMs, roiAllMs }
    currentDetections: [], // ordered when reading order succeeds: [{ x, y, w, h, rx, ry, rw, rh, score, order, col, posInCol, colSize }]
    currentColumns: [], // number[][] (0-based indices into currentDetections)
    lastRoTiming: null,
    hoveredIndex: -1,
    objectUrl: null,
    stage1Provider: 'wasm',
    inputPadShape: null,
    stageTimingsMs: { enc1: null, enc2: null, fpnHead: null, roiAlign: null, charGnn: null, colTf: null },
  };

  function setStatus(mode, text) {
    el.statusDot.className = 'status-dot';
    if (mode === 'webgpu' || mode === 'webgl') el.statusDot.classList.add('is-gpu');
    else if (mode === 'wasm') el.statusDot.classList.add('is-wasm');
    else if (mode === 'error') el.statusDot.classList.add('is-error');
    else el.statusDot.classList.add('is-loading');
    el.statusText.textContent = text;
  }

  /** @type {number | null} */
  let recoveryTimer = null;

  function showOverlay(title, detail, progressPct = null) {
    el.showPrevious.hidden = true;
    if (recoveryTimer === null) {
      recoveryTimer = window.setTimeout(() => { el.recovery.hidden = false; }, 15000);
    }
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
    clearTimeout(recoveryTimer);
    recoveryTimer = null;
    el.recovery.hidden = true;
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

  function resetResultMetrics() {
    el.metricCount.textContent = '-';
    el.metricInferMs.textContent = '-';
    el.metricInferMs.title = '';
    el.metricTensor.textContent = '-';
    el.metricBackend.textContent = webGl.pinned || iosWebGpu.pinned ? 'WASM (安全モード)' : '-';
    el.metricBackend.title = '';
    el.timingBreakdown.textContent = '';
    el.timingBreakdown.title = '';
    state.result = null;
    window.__KUZUSHIJI_DEMO_STATE__ = null;
  }

  function reportError(title, error, overlayTitle = null) {
    const message = errorMessage(error);
    state.hasError = true;
    if (!state.result) resetResultMetrics();
    setStatus('error', title);
    el.backendNote.className = 'backend-note is-error';
    const previous = state.result ? `前回の結果を表示しています。${state.readingOrderError}` : '';
    el.backendNote.textContent = `${title}: ${message} ${previous}`;
    if (overlayTitle) {
      showOverlay(overlayTitle, `${message} ${previous}`);
      el.showPrevious.hidden = !state.result;
      el.recovery.hidden = false;
    }
  }

  function mobileBackendNote() {
    return `モバイル: 入力長辺 ${ENV.detLongSide}px、余白を加える前の面積は ${ENV.maxMobilePixels.toLocaleString('ja-JP')} 画素まで。WASM 実行時は ${ENV.wasmNumThreads} スレッド。`;
  }

  function canStillUseWebGl() {
    return ENV.allowWebGl && !webGl.pinned && !webGl.failureReason;
  }

  function updateBackendReadout() {
    const backends = state.result?.backends ?? state.backends;
    const { det, charGnn, colTf } = backends;
    const detectionOnly = Boolean(det && !state.readingOrderAvailable);
    const outcomes = state.result?.stages;
    const stages = STAGES.filter((key) => !outcomes || outcomes[key] === 'completed' || outcomes[key] === 'reused');
    const providers = stages.map((key) => backends[key]);
    const hasWebGpu = providers.includes('webgpu');
    const hasWebGl = providers.includes('webgl');
    const hasGpu = hasWebGpu || hasWebGl;
    const gpuName = hasWebGl ? 'WebGL' :
      state.stage1Provider === 'ios-webgpu-fp16-split3' ? 'iOS WebGPU FP16' : 'WebGPU';
    const hasWasm = providers.includes('wasm');
    const allReady = stages.length === STAGES.length && providers.every(Boolean);
    const pinned = webGl.pinned || iosWebGpu.pinned || ENV.iosWebgpuPinnedWasm;
    const pinnedNote = iosWebGpu.pinned ? (iosWebGpu.pinReason || IOS_WEBGPU_PINNED_NOTE) : webGl.pinNote;
    const gpuMode = ENV.allowWebGpu ? 'WebGPU 既定' : (canStillUseWebGl() ? (ENV.isIOS ? 'WebGL 指定' : 'WebGL 既定') : '');
    const isCompactLandscape = Boolean(compactLandscapeQuery?.matches);
    const stageSummary = STAGES.map((key) => {
      const outcome = outcomes?.[key];
      const label = `${STAGE_LABELS[key]}: `;
      if (outcome === 'skipped') return label + '未実行';
      if (outcome === 'failed') return label + (backends[key] ? `${backends[key]}（失敗）` : '失敗');
      return label + (backends[key] || '未読込') + (outcome === 'reused' ? '（再利用）' : '');
    }).join(' / ');
    const reasons = new Map();
    for (const key of stages) {
      const reason = (state.result?.fallbackReasons ?? state.fallbackReasons)[key];
      if (!reason || (pinned && reason === pinnedNote)) continue;
      if (!reasons.has(reason)) reasons.set(reason, []);
      reasons.get(reason).push(STAGE_LABELS[key]);
    }
    const notes = [];
    if (pinned) notes.push(pinnedNote);
    el.webglRetryBtn.hidden = !webGl.pinned;
    el.webgpuRetryBtn.hidden = !iosWebGpu.pinned && !ENV.iosWebgpuPinnedWasm;
    if (hasGpu) {
      el.metricBackend.textContent = !hasWasm ? gpuName : hasWebGl
        ? (isCompactLandscape ? 'WGL/CPU' : 'WebGL + WASM')
        : (isCompactLandscape ? 'WebGPU/CPU' : `${gpuName} + WASM`);
    } else {
      el.metricBackend.textContent = pinned ? 'WASM (安全モード)' : (hasWasm || !gpuMode ? 'WASM (CPU)' : '-');
    }
    el.metricBackend.title = stageSummary;
    if (hasWebGl && !webGl.ready) {
      setStatus('loading', `WebGL 解放済み${detectionOnly ? '（検出のみ）' : ''}`);
      notes.push(`前回の実行先は ${stageSummary}。`);
    } else if (pinned && !hasGpu) {
      setStatus('wasm', webGl.pinned && pinnedNote !== WEBGL_PINNED_NOTE ? 'WASM 固定（終了記録を確認できません）' : PINNED_STATUS);
    } else if (!det) {
      const mode = gpuMode || (ENV.forceWasmParam ? 'WASM 指定' : 'WASM 既定');
      setStatus(gpuMode ? 'loading' : 'wasm', `待機中（${mode}・推論時にモデル読込）`);
      if (!ENV.isMobile) {
        if (ENV.webGpuDisabledReason) notes.push(`${ENV.webGpuDisabledReason}。`);
      } else if (gpuMode && !ENV.isIOS) {
        notes.push(MOBILE_WEBGL_NOTE);
      } else if (!pinned) {
        notes.push(`${webGl.failureReason || ENV.webGlDisabledReason}。`);
      }
    } else if (detectionOnly) {
      setStatus(det, `${hasGpu ? gpuName : 'WASM'}（検出のみ）`);
    } else if (outcomes && stages.length < STAGES.length) {
      const label = hasGpu ? (hasWasm ? `${gpuName} + WASM` : gpuName) : 'WASM';
      setStatus(det, `${label} 稼働中（${stages.map((k) => STAGE_LABELS[k]).join('・')}のみ）`);
      notes.push(`${stageSummary}。`);
    } else if (hasGpu && hasWasm) {
      const tag = (backend) => backend === 'webgpu' ? 'GPU' : backend === 'webgl' ? 'WebGL' : backend === 'wasm' ? 'WASM' : '未';
      setStatus(
        'webgpu',
        isCompactLandscape
          ? (hasWebGl ? 'WebGL/WASM 混在' : 'GPU/WASM 混在')
          : `${gpuName} + WASM（検出:${tag(det)} / 文字:${tag(charGnn)} / 列:${tag(colTf)}）`
      );
      notes.push(`${stageSummary}。`);
    } else if (hasGpu) {
      setStatus('webgpu', allReady ? `${gpuName} 稼働中（全段 ${hasWebGl ? 'WebGL' : 'GPU'}）` : `${gpuName} 稼働中`);
      notes.push(allReady
        ? `検出・読み順推定の全段を ${hasWebGl ? 'WebGL（TensorFlow.js）で' : 'WebGPU で'}実行します。`
        : `初期化済みのモデルは ${gpuName} で実行します。`);
    } else if (ENV.iosWasmDefault || ENV.iosWebgpuPinnedWasm) {
      setStatus('wasm', 'WASM（安全モード）');
      notes.push(`${IOS_WASM_REASON}。`);
    } else {
      setStatus(
        'wasm',
        ENV.forceWasmParam ? 'WASM（CPU・URL 指定）' : 'WASM（CPU フォールバック）'
      );
    }
    if (!det) notes.push('モデルは初回推論時に読み込みます。');
    if (detectionOnly) notes.push(`読み順推定を利用できないため、検出枠だけを表示します（${state.readingOrderError}）。`);
    for (const [reason, labels] of reasons) {
      notes.push(`${labels.join('・')}: ${ENV.isMobile ? 'WASM。' : ''}${reason}。`);
    }
    if (hasWebGl && webGl.failureReason && !pinned) {
      notes.push(`${webGl.failureReason}。次の推論からは WASM（CPU）で実行します。`);
    }
    if (ENV.isMobile) notes.push(mobileBackendNote());
    const warning = pinned || detectionOnly || reasons.size || (!gpuMode && !ENV.iosWasmDefault);
    el.backendNote.className = warning ? 'backend-note is-warning' : 'backend-note';
    el.backendNote.textContent = notes.join(' ');
  }

  /**
   * Stream-fetch a binary model with weighted overall progress reporting.
   */
  function fetchModelWithProgress(url, label, basePct, spanPct, signal) {
    return download(url, label, signal, async (resp, touch) => {
      const length = Number(resp.headers.get('content-length'));
      if (!resp.body || !Number.isSafeInteger(length) || length < 1) {
        showOverlay(`${label} を読み込んでいます`, 'モデルデータを展開中...', basePct + spanPct * 0.5);
        return verifyModelBytes(url, new Uint8Array(await resp.arrayBuffer()));
      }
      let merged = new Uint8Array(length);
      const reader = resp.body.getReader();
      let received = 0;
      try {
        while (true) {
          const { done, value } = await reader.read();
          touch();
          if (done) break;
          const end = received + value.byteLength;
          if (end > merged.byteLength) {
            const grown = new Uint8Array(Math.max(end, merged.byteLength * 2));
            grown.set(merged);
            merged = grown;
          }
          merged.set(value, received);
          received = end;
          const pct = basePct + Math.min(1, received / length) * spanPct;
          showOverlay(`${label} をダウンロードしています`,
            `${(received / 1e6).toFixed(1)} MB / ${(length / 1e6).toFixed(1)} MB (${Math.round(pct)}%)`, pct);
        }
        return verifyModelBytes(url, merged.subarray(0, received));
      } finally {
        reader.releaseLock();
      }
    });
  }

  async function verifySha256(bytes, expected, label) {
    if (!expected || !crypto.subtle) return;
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const digestBytes = new Uint8Array(digest);
    const actualHex = Array.from(digestBytes, (value) => value.toString(16).padStart(2, '0')).join('');
    const actualBase64 = btoa(String.fromCharCode(...digestBytes));
    if (actualHex !== expected && actualBase64 !== expected) {
      throw new Error(`${label} の SHA-256 検証に失敗しました（期待値 ${expected} / 実測値 ${actualHex}）`);
    }
  }

  async function verifyModelBytes(url, bytes) {
    await verifySha256(bytes, MODEL_SHA256[url], 'モデル');
    return bytes;
  }

  /** 通信だけに期限を付ける。計算や GPU のロックは完了前に解放しない。
   * @template T
   * @param {string} url
   * @param {string} label
   * @param {AbortSignal} parent
   * @param {(response: Response, touch: () => void) => Promise<T>} read
   * @returns {Promise<T>}
   */
  async function download(url, label, parent, read) {
    checkAbort(parent);
    const controller = new AbortController();
    const { signal } = controller;
    const timeout = new Error(`${label} の取得がタイムアウトしました。再試行してください。`);
    const cancel = () => controller.abort(abortReason(parent));
    parent.addEventListener('abort', cancel, { once: true });
    let timer;
    const touch = () => {
      checkAbort(signal);
      clearTimeout(timer);
      timer = setTimeout(() => controller.abort(timeout), 90_000);
    };
    const transfer = async () => {
      touch();
      const response = await fetch(url, { signal });
      touch();
      if (!response.ok) throw new Error(`${label} の取得に失敗しました (HTTP ${response.status})`);
      return read(response, touch);
    };
    try {
      const cancelled = new Promise((_, reject) => signal.addEventListener('abort',
        () => reject(parent.aborted ? abortReason(parent) : timeout), { once: true }));
      return await Promise.race([transfer(), cancelled]);
    } catch (err) {
      controller.abort();
      throw err;
    } finally {
      clearTimeout(timer);
      parent.removeEventListener('abort', cancel);
    }
  }

  /** 最初に失敗したファイルの理由を保ち、同じ組の残りの通信だけを中止する。 */
  async function downloadGroup(parent, jobs) {
    const group = new AbortController();
    const scope = createScopedSignal(group.signal, parent);
    try {
      return await Promise.all(jobs.map((job) => job(scope.signal)));
    } catch (error) {
      group.abort();
      throw error;
    } finally {
      scope.cleanup();
    }
  }

  let ortPromise = null;
  let ortMjsBlobUrl = null;
  let ortRuntime = null;
  let ortScriptTimedOut = false;
  const externalOrt = window.ort;
  let webGpuProbePromise = null;
  let webGpuDevice = null;
  let webGpuFailureReason = '';
  let pageDisposed = false;
  // 履歴から戻ったら新しい信号を発行する。遅延した旧処理には中止済みの信号が残る。
  let pageLifetime = new AbortController();

  function createScopedSignal(signal, pageSignal) {
    if (!signal || signal === pageSignal) return { signal: pageSignal, cleanup() {} };
    const ctrl = new AbortController();
    const abortFrom = (src) => {
      if (!ctrl.signal.aborted) ctrl.abort(src.reason);
    };
    if (pageSignal.aborted) {
      abortFrom(pageSignal);
      return { signal: ctrl.signal, cleanup() {} };
    }
    if (signal.aborted) {
      abortFrom(signal);
      return { signal: ctrl.signal, cleanup() {} };
    }
    const onPageAbort = () => abortFrom(pageSignal);
    const onExtAbort = () => abortFrom(signal);
    pageSignal.addEventListener('abort', onPageAbort, { once: true });
    signal.addEventListener('abort', onExtAbort, { once: true });
    return {
      signal: ctrl.signal,
      cleanup() {
        pageSignal.removeEventListener('abort', onPageAbort);
        signal.removeEventListener('abort', onExtAbort);
      },
    };
  }

  function destroyWebGpuDevice() {
    const device = webGpuDevice;
    webGpuDevice = null;
    if (!webGpuFailureReason) webGpuProbePromise = null;
    device?.destroy();
  }

  // 古いブラウザーでは AbortSignal の補助メソッドや reason がありません。
  /** @param {AbortSignal} signal */
  function abortReason(signal) {
    return signal.reason ?? new DOMException('処理を中止しました', 'AbortError');
  }

  /** @param {AbortSignal} signal */
  function checkAbort(signal) {
    if (signal.aborted) throw abortReason(signal);
  }

  function assertPageActive() {
    if (pageDisposed) throw new DOMException('ページの終了に伴い処理を中止しました', 'AbortError');
  }

  function hasActiveWebGpuSession() {
    return hasIosWebGpuSession() ||
      STAGES.some((key) => state.sessions[key] && state.backends[key] === 'webgpu');
  }

  function hasIosWebGpuSession() {
    return Object.values(iosWebGpu.sessions).some(Boolean);
  }

  function maybeDestroyUnusedWebGpuDevice() {
    const stages = RO ? STAGES : ['det'];
    if (webGpuDevice && !hasActiveWebGpuSession() &&
      (webGpuFailureReason || stages.every((key) => state.backends[key] === 'wasm'))) {
      destroyWebGpuDevice();
    }
  }

  function revokeOrtMjsBlobUrl() {
    if (ortMjsBlobUrl) {
      URL.revokeObjectURL(ortMjsBlobUrl);
      ortMjsBlobUrl = null;
    }
  }

  function releasePreloadedWasmBinary() {
    if (ortRuntime?.env.wasm.wasmBinary) ortRuntime.env.wasm.wasmBinary = undefined;
  }

  async function loadOrtScript(bundle) {
    if (ortScriptTimedOut) throw new Error('実行環境を再読み込みし、画像を選び直してください。');
    const script = document.createElement('script');
    const scriptBytes = new Uint8Array(await download(
      `${ORT_WASM_CDN}${bundle}`,
      'ONNX Runtime Web JavaScript',
      pageLifetime.signal,
      (response) => response.arrayBuffer()
    ));
    await verifySha256(scriptBytes, ORT_SHA256[bundle], 'ONNX Runtime Web JavaScript');
    const scriptUrl = URL.createObjectURL(new Blob([scriptBytes], { type: 'text/javascript' }));
    script.src = scriptUrl;
    let timer;
    const previous = window.ort;
    try {
      await new Promise((resolve, reject) => {
        script.onload = () => resolve();
        script.onerror = () => reject(new Error('ONNX Runtime Web の読み込みに失敗しました。ネットワーク接続を確認してください。'));
        timer = setTimeout(() => {
          // タグ削除後も古いスクリプトが実行され得る。別のバンドルと混ぜない。
          ortScriptTimedOut = true;
          reject(new Error('ONNX Runtime Web がタイムアウトしました。ページを再読み込みし、画像を選び直してください。'));
        }, 30_000);
        document.head.appendChild(script);
      });
      if (!window.ort || window.ort === previous) throw new Error('ONNX Runtime Web が初期化されませんでした。');
      return window.ort;
    } finally {
      clearTimeout(timer);
      script.onload = script.onerror = null;
      script.remove();
      URL.revokeObjectURL(scriptUrl);
    }
  }

  async function prepareOrt(bundle, signal) {
    const runtime = externalOrt || await loadOrtScript(bundle);
    checkAbort(signal);
    const config = runtime.env.wasm;
    Object.assign(config, { numThreads: ENV.wasmNumThreads, simd: true, proxy: false });
    if (externalOrt) config.wasmPaths = ORT_WASM_CDN;
    else {
      // ORT は初期化失敗も記憶する。通信を先に完了し、失敗時はモデルを要求しない。
      const variant = bundle === 'ort.webgpu.min.js' ? '.asyncify' : '';
      const base = `${ORT_WASM_CDN}ort-wasm-simd-threaded${variant}`;
      const [moduleText, binary] = await downloadGroup(signal, [
        (s) => download(`${base}.mjs`, 'ONNX Runtime モジュール', s, (r) => r.text()),
        (s) => download(`${base}.wasm`, 'ONNX Runtime WASM 本体', s, (r) => r.arrayBuffer()),
      ]);
      checkAbort(signal);
      await verifySha256(
        new TextEncoder().encode(moduleText),
        ORT_SHA256[`ort-wasm-simd-threaded${variant}.mjs`],
        'ONNX Runtime モジュール'
      );
      await verifySha256(
        new Uint8Array(binary),
        ORT_SHA256[`ort-wasm-simd-threaded${variant}.wasm`],
        'ONNX Runtime WASM 本体'
      );
      revokeOrtMjsBlobUrl();
      ortMjsBlobUrl = URL.createObjectURL(new Blob([moduleText], { type: 'text/javascript' }));
      config.wasmPaths = { mjs: ortMjsBlobUrl };
      config.wasmBinary = binary;
    }
    state.loadedOrtBundle = bundle;
    ortRuntime = runtime;
    return runtime;
  }

  function ensureOrtLoaded(bundle, signal) {
    checkAbort(signal);
    ortPromise ??= prepareOrt(bundle, signal).catch((err) => {
      ortPromise = null;
      throw err;
    });
    return ortPromise;
  }

  // 最初のセッションが作れなかった実行系だけを捨てる。稼働中の他段は維持する。
  function resetUnusedOrt() {
    if (externalOrt || hasIosWebGpuSession() ||
      STAGES.some((key) => state.sessions[key] && !state.sessions[key].isWebGl)) return false;
    releasePreloadedWasmBinary();
    revokeOrtMjsBlobUrl();
    ortRuntime = ortPromise = state.loadedOrtBundle = null;
    return true;
  }

  function probeWebGpuOnce(signal) {
    if (!webGpuProbePromise) {
      webGpuProbePromise = (async () => {
        if (!ENV.allowWebGpu) {
          return { available: false, reason: ENV.webGpuDisabledReason };
        }
        try {
          assertPageActive();
          const gpu = navigator.gpu;
          if (!gpu) return { available: false, reason: 'このブラウザまたは実行環境は WebGPU に対応していません' };
          const adapter = await gpu.requestAdapter();
          checkAbort(signal);
          assertPageActive();
          if (!adapter) return { available: false, reason: 'GPU アダプタを取得できませんでした' };

          const limits = adapter.limits;
          if (ENV.iosWebgpuDefault && !adapter.features?.has('shader-f16')) {
            return { available: false, reason: '' };
          }
          if (ENV.iosWebgpuDefault &&
            ((limits?.maxStorageBufferBindingSize || 0) < IOS_WEBGPU_MIN_BUFFER_BYTES ||
             (limits?.maxBufferSize || 0) < IOS_WEBGPU_MIN_BUFFER_BYTES)) {
            return { available: false, reason: '' };
          }
          const iosMaxBuffer = ENV.iosWebgpuDefault ? IOS_WEBGPU_MAX_BUFFER_BYTES : MAX_GPU_BUFFER_BYTES;
          const desiredBinding = Math.min(limits?.maxStorageBufferBindingSize || 0, iosMaxBuffer);
          const desiredBuffer = Math.min(limits?.maxBufferSize || 0, iosMaxBuffer);
          const requiredLimits = {
            maxStorageBufferBindingSize: desiredBinding || undefined,
            maxBufferSize: desiredBuffer || undefined,
            maxComputeWorkgroupStorageSize: limits?.maxComputeWorkgroupStorageSize,
            maxComputeInvocationsPerWorkgroup: limits?.maxComputeInvocationsPerWorkgroup,
          };
          const requiredFeatures = adapter.features?.has('shader-f16') ? ['shader-f16'] : [];
          let device;
          try {
            device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
          } catch (reqErr) {
            checkAbort(signal);
            assertPageActive();
            console.warn('[kuzushiji-demo] WebGPU requiredLimits request failed; retrying default device:', reqErr);
            device = await adapter.requestDevice({ requiredFeatures });
          }
          if (ENV.iosWebgpuDefault && !device.features?.has('shader-f16')) {
            device.destroy();
            return { available: false, reason: '' };
          }
          if (pageDisposed || signal.aborted) {
            device.destroy();
            checkAbort(signal);
            assertPageActive();
          }
          webGpuDevice = device;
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
          if (signal.aborted) {
            webGpuProbePromise = null;
            throw abortReason(signal);
          }
          const reason = errorMessage(err);
          webGpuFailureReason ||= reason;
          maybeDestroyUnusedWebGpuDevice();
          return { available: false, reason };
        }
      })();
    }
    return webGpuProbePromise;
  }

  function makeDeviceLostRejector(device) {
    let cached = null;
    return () => {
      cached ??= device.lost.then((info) => {
        const reason = info?.reason || 'unknown';
        const message = info?.message || '';
        throw new Error(`WebGPU device lost (${reason})${message ? `: ${message}` : ''}`);
      });
      return cached;
    };
  }

  function raceWithDeviceLost(lostPromiseFactory, workPromise) {
    return Promise.race([workPromise, lostPromiseFactory()]);
  }

  function makeIosWebGpuEpConfig(layout) {
    return [{
      name: 'webgpu',
      device: iosWebGpu.device,
      preferredLayout: layout,
      storageBufferCacheMode: 'lazyRelease',
      uniformBufferCacheMode: 'lazyRelease',
      enableMatmulFp32Accumulation: true,
    }];
  }

  function makeIosWebGpuSessionOptions(layout, preferredOutputLocation) {
    return {
      executionProviders: makeIosWebGpuEpConfig(layout),
      preferredOutputLocation,
      graphOptimizationLevel: 'extended',
      enableCpuMemArena: false,
      enableMemPattern: false,
      extra: {
        session: {
          use_ort_model_bytes_directly: '1',
          use_ort_model_bytes_for_initializers: '1',
        },
        optimization: {
          disable_specified_optimizers: 'ConstantFolding',
        },
      },
    };
  }

  async function releaseIosWebGpuSessions() {
    const sessions = Object.values(iosWebGpu.sessions);
    iosWebGpu.sessions = { enc1: null, enc2: null, head: null };
    iosWebGpu.roiPipeline = null;
    iosWebGpu.lockReason = '';
    await Promise.all(sessions.map((session) => releaseSession(session)));
    iosWebGpu.device?.destroy?.();
    iosWebGpu.device = null;
    if (webGpuDevice) destroyWebGpuDevice();
  }

  async function ensureIosWebGpuStage1(signal) {
    if (iosWebGpu.sessions.head) return true;
    const probe = await probeWebGpuOnce(signal);
    if (!probe.available || !webGpuDevice) return false;
    await ensureOrtLoaded('ort.webgpu.min.js', signal);
    iosWebGpu.device = webGpuDevice;
    const stageDefinitions = [
      {
        key: 'enc1',
        url: MODEL_URLS.detEnc1,
        label: '検出エンコーダ 1',
        layout: 'NHWC',
        // ORT 1.32 dev on iOS cannot reliably feed an ORT-created gpu-buffer
        // output into another session created with the page-supplied GPUDevice.
        // Keep split-session boundaries CPU-visible and reserve GPU ownership
        // for the final feature map consumed directly by WGSL RoIAlign.
        outputLocation: { c2: 'cpu', c3: 'cpu', x2: 'cpu' },
      },
      {
        key: 'enc2',
        url: MODEL_URLS.detEnc2,
        label: '検出エンコーダ 2',
        layout: 'NHWC',
        outputLocation: { c4: 'cpu', c5: 'cpu' },
      },
      {
        key: 'head',
        url: MODEL_URLS.detHead,
        label: '検出 FPN・ヘッド',
        layout: 'NCHW',
        outputLocation: { hm_logits: 'cpu', wh: 'cpu', off: 'cpu', feat: 'gpu-buffer' },
      },
    ];
    try {
      for (const definition of stageDefinitions) {
        // 通信中は安全網を武装しない。モデル取得後の危険区間だけを記録する。
        let modelBytes = await fetchModelWithProgress(
          definition.url,
          definition.label,
          0,
          72,
          signal
        );
        try {
          writeIosWebGpuInflight(definition.key);
          const session = await ortRuntime.InferenceSession.create(
            modelBytes,
            makeIosWebGpuSessionOptions(definition.layout, definition.outputLocation)
          );
          iosWebGpu.sessions[definition.key] = session;
          if (definition.key === 'enc1') releasePreloadedWasmBinary();
          await raceWithDeviceLost(
            makeDeviceLostRejector(iosWebGpu.device),
            iosWebGpu.device.queue.onSubmittedWorkDone()
          );
        } finally {
          modelBytes = null;
          clearIosWebGpuInflight();
        }
      }
      iosWebGpu.lostPromise = makeDeviceLostRejector(iosWebGpu.device);
      return true;
    } catch (error) {
      await releaseIosWebGpuSessions();
      throw error;
    }
  }

  const IOS_ROI_WGSL = `
struct Params {
  num_rois: u32,
  feat_h: u32,
  feat_w: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> feat_packed: array<u32>;
@group(0) @binding(1) var<storage, read> rois: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pooled_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
fn read_feat_f16(idx: u32) -> f32 {
  let pair = unpack2x16float(feat_packed[idx >> 1u]);
  return select(pair.x, pair.y, (idx & 1u) != 0u);
}
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bin_idx = wid.x;
  let box_idx = wid.y;
  let c = lid.x;
  if (box_idx >= params.num_rois || bin_idx >= 9u || c >= 256u) { return; }
  let ph = bin_idx / 3u;
  let pw = bin_idx % 3u;
  let b = rois[box_idx];
  let x1 = b.x;
  let y1 = b.y;
  let x2 = x1 + max(b.z, 1.0);
  let y2 = y1 + max(b.w, 1.0);
  let roi_start_w = x1 * 0.25 - 0.5;
  let roi_start_h = y1 * 0.25 - 0.5;
  let roi_end_w = x2 * 0.25 - 0.5;
  let roi_end_h = y2 * 0.25 - 0.5;
  let bin_size_h = (roi_end_h - roi_start_h) / 3.0;
  let bin_size_w = (roi_end_w - roi_start_w) / 3.0;
  let grid_h = clamp(i32(ceil(bin_size_h)), 1, 64);
  let grid_w = clamp(i32(ceil(bin_size_w)), 1, 64);
  let inv_count = 1.0 / f32(grid_h * grid_w);
  let fh_i = i32(params.feat_h);
  let fw_i = i32(params.feat_w);
  let fh_f = f32(params.feat_h);
  let fw_f = f32(params.feat_w);
  let c_off = c * params.feat_h * params.feat_w;
  var acc: f32 = 0.0;
  for (var iy: i32 = 0; iy < grid_h; iy = iy + 1) {
    let yy = roi_start_h + f32(ph) * bin_size_h + (f32(iy) + 0.5) * bin_size_h / f32(grid_h);
    for (var ix: i32 = 0; ix < grid_w; ix = ix + 1) {
      let xx = roi_start_w + f32(pw) * bin_size_w + (f32(ix) + 0.5) * bin_size_w / f32(grid_w);
      if (yy < -1.0 || yy > fh_f || xx < -1.0 || xx > fw_f) { continue; }
      var y = max(yy, 0.0);
      var x = max(xx, 0.0);
      var y_low = i32(floor(y));
      var x_low = i32(floor(x));
      var y_high: i32;
      var x_high: i32;
      if (y_low >= fh_i - 1) {
        y_high = fh_i - 1;
        y_low = fh_i - 1;
        y = f32(y_low);
      } else { y_high = y_low + 1; }
      if (x_low >= fw_i - 1) {
        x_high = fw_i - 1;
        x_low = fw_i - 1;
        x = f32(x_low);
      } else { x_high = x_low + 1; }
      let ly = y - f32(y_low);
      let lx = x - f32(x_low);
      let hy = 1.0 - ly;
      let hx = 1.0 - lx;
      let row_low = u32(y_low) * params.feat_w;
      let row_high = u32(y_high) * params.feat_w;
      let v00 = read_feat_f16(c_off + row_low + u32(x_low));
      let v01 = read_feat_f16(c_off + row_low + u32(x_high));
      let v10 = read_feat_f16(c_off + row_high + u32(x_low));
      let v11 = read_feat_f16(c_off + row_high + u32(x_high));
      acc = acc + (hy * hx) * v00 + (hy * lx) * v01 + (ly * hx) * v10 + (ly * lx) * v11;
    }
  }
  pooled_out[(box_idx * 256u + c) * 9u + bin_idx] = acc * inv_count;
}`;

  async function runIosRoiAlign(featTensor, boxes, featH, featW, signal) {
    const n = boxes.length;
    if (n === 0) return new Float32Array(0);
    if (!featTensor?.gpuBuffer || !iosWebGpu.device || !iosWebGpu.lostPromise) {
      throw new Error('FP16 feat の GPU バッファを取得できませんでした');
    }
    const device = iosWebGpu.device;
    const rois = new Float32Array(n * 4);
    boxes.forEach((box, index) => {
      rois[index * 4] = box.rx;
      rois[index * 4 + 1] = box.ry;
      rois[index * 4 + 2] = box.rw;
      rois[index * 4 + 3] = box.rh;
    });
    const outputBytes = n * ROI_DIM * 4;
    const storageBytes = Math.max(16, outputBytes);
    const featBytes = 256 * featH * featW * 2;
    const roiBuffer = device.createBuffer({ size: Math.max(16, rois.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outputBuffer = device.createBuffer({ size: storageBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const paramBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const staging = device.createBuffer({ size: storageBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      device.queue.writeBuffer(roiBuffer, 0, rois);
      device.queue.writeBuffer(paramBuffer, 0, new Uint32Array([n, featH, featW, 0]));
      const module = device.createShaderModule({ code: IOS_ROI_WGSL });
      const pipeline = iosWebGpu.roiPipeline ??= device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: featTensor.gpuBuffer, offset: 0, size: featBytes } },
          { binding: 1, resource: { buffer: roiBuffer } },
          { binding: 2, resource: { buffer: outputBuffer } },
          { binding: 3, resource: { buffer: paramBuffer } },
        ],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(9, n, 1);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, staging, 0, outputBytes);
      device.queue.submit([encoder.finish()]);
      await raceWithDeviceLost(iosWebGpu.lostPromise, staging.mapAsync(GPUMapMode.READ));
      checkAbort(signal);
      return new Float32Array(staging.getMappedRange(0, outputBytes)).slice();
    } finally {
      try { staging.unmap(); } catch {}
      roiBuffer.destroy();
      outputBuffer.destroy();
      paramBuffer.destroy();
      staging.destroy();
    }
  }

  async function runIosWebGpuDetection(prep, signal, operation) {
    try {
      const available = await withIosWebGpuLock(signal, async () => {
      const started = performance.now();
      await ensureIosWebGpuStage1(signal);
      if (!iosWebGpu.sessions.head) return null;
      writeIosWebGpuInflight('infer');
      const imgTensor = new ortRuntime.Tensor('float32', prep.input.data, prep.input.dims);
      const lost = iosWebGpu.lostPromise;
      let enc1Out = null;
      let enc2Out = null;
      let headOut = null;
      try {
        let stageStarted = performance.now();
        enc1Out = await raceWithDeviceLost(lost, iosWebGpu.sessions.enc1.run({ images: imgTensor }));
        state.stageTimingsMs.enc1 = performance.now() - stageStarted;
        await raceWithDeviceLost(lost, iosWebGpu.device.queue.onSubmittedWorkDone());
        stageStarted = performance.now();
        enc2Out = await raceWithDeviceLost(lost, iosWebGpu.sessions.enc2.run({ x2: enc1Out.x2 }));
        state.stageTimingsMs.enc2 = performance.now() - stageStarted;
        disposeTensor(enc1Out.x2);
        enc1Out.x2 = null;
        await raceWithDeviceLost(lost, iosWebGpu.device.queue.onSubmittedWorkDone());
        stageStarted = performance.now();
        headOut = await raceWithDeviceLost(lost, iosWebGpu.sessions.head.run({
          c2: enc1Out.c2, c3: enc1Out.c3, c4: enc2Out.c4, c5: enc2Out.c5,
        }));
        state.stageTimingsMs.fpnHead = performance.now() - stageStarted;
        disposeTensor(enc1Out.c2);
        disposeTensor(enc1Out.c3);
        disposeTensor(enc2Out.c4);
        disposeTensor(enc2Out.c5);
        enc1Out = null;
        enc2Out = null;
        const hmData = new Float32Array(await headOut.hm_logits.getData());
        const whData = new Float32Array(await headOut.wh.getData());
        const offData = new Float32Array(await headOut.off.getData());
        const [, , featH, featW] = headOut.feat.dims;
        const allCandidates = decodeCenterNetPeaks(
          hmData, whData, offData, featH, featW, prep.newW, prep.newH, prep.scale,
          MIN_SLIDER_THRESH, prep.origW, prep.origH
        );
        const roiStart = performance.now();
        const allRoiPooled = await runIosRoiAlign(headOut.feat, allCandidates, featH, featW, signal);
        const roiAllMs = performance.now() - roiStart;
        operation.stages.det = 'completed';
        state.stage1Provider = 'ios-webgpu-fp16-split3';
        state.stageTimingsMs.roiAlign = roiAllMs;
        state.backends.det = 'webgpu';
        state.fallbackReasons.det = '';
        return {
          hmData, whData, offData, fh: featH, fw: featW, allCandidates, allRoiPooled,
          detInferMs: performance.now() - started - roiAllMs, roiAllMs,
        };
      } finally {
        disposeTensor(headOut?.hm_logits);
        disposeTensor(headOut?.wh);
        disposeTensor(headOut?.off);
        disposeTensor(headOut?.feat);
        disposeTensor(enc1Out?.c2);
        disposeTensor(enc1Out?.c3);
        disposeTensor(enc1Out?.x2);
        disposeTensor(enc2Out?.c4);
        disposeTensor(enc2Out?.c5);
        disposeTensor(imgTensor);
        clearIosWebGpuInflight();
      }
      });
      if (available === null && iosWebGpu.lockReason) {
        state.fallbackReasons.det = iosWebGpu.lockReason;
      }
      return available;
    } catch (error) {
      if (signal?.aborted || pageDisposed || isAbortError(error)) {
        clearIosWebGpuInflight();
        throw error;
      }
      const message = errorMessage(error);
      await releaseIosWebGpuSessions();
      if (!isDownloadError(error)) pinIosWebGpuWasm(message);
      throw error;
    }
  }

  async function withIosWebGpuLock(signal, operation) {
    if (!navigator.locks) {
      iosWebGpu.lockReason = IOS_WEBGPU_LOCK_UNAVAILABLE_REASON;
      return null;
    }
    let acquired = false;
    const result = await navigator.locks.request(IOS_WEBGPU_LOCK_NAME, { mode: 'exclusive', ifAvailable: true }, async (lock) => {
      if (!lock) return null;
      acquired = true;
      return operation();
    });
    if (!acquired) {
      iosWebGpu.lockReason = IOS_WEBGPU_OTHER_TAB_REASON;
      return null;
    }
    iosWebGpu.lockReason = '';
    return result;
  }

  function webGlAbortError() {
    return new DOMException('ページ離脱に伴い WebGL 処理を中止しました', 'AbortError');
  }

  /** @param {{dispose(): void} | null | undefined} target GraphModel・テンソル・テンソルの入れ物 */
  function disposeTfSafely(target) {
    try {
      if (target) window.tf.dispose(target);
    } catch (err) {
      console.warn('[kuzushiji-demo] TF.js resource disposal failed:', err);
    }
  }

  /** @param {{dispose(): void} | null | undefined} model */
  function disposeTfModel(model) {
    try {
      model?.dispose();
    } catch (err) {
      console.warn('[kuzushiji-demo] TF.js model disposal failed:', err);
    }
  }

  /**
   * ページが所有する WebGL 資源（GraphModel・バックエンド・コンテキスト）をすべて解放し、世代を進めます。
   * 進行中の古い非同期処理は世代不一致で中止され、結果は描画されません。
   */
  function teardownWebGl() {
    webGl.generation++;
    webGl.initPromise = null;
    webGl.ready = false;
    for (const key of STAGES) {
      const session = state.sessions[key];
      if (!session?.isWebGl) continue;
      // state.backends は「表示中の結果を実行した先」の記録として残し、次の ensureSession で更新します。
      state.sessions[key] = null;
      session.release();
    }
    const gl = webGl.gl;
    webGl.canvas?.removeEventListener('webglcontextlost', onWebGlContextLost);
    webGl.canvas = null;
    webGl.gl = null;
    const tf = window.tf;
    try {
      const factory = tf?.findBackendFactory?.('webgl');
      if (factory) {
        webGl.backendFactory = factory;
        tf.removeBackend('webgl');
      }
    } catch (err) {
      console.warn('[kuzushiji-demo] WebGL backend disposal failed:', err);
    }
    try {
      if (gl && !gl.isContextLost()) gl.getExtension('WEBGL_lose_context')?.loseContext();
    } catch (err) {
      console.warn('[kuzushiji-demo] WebGL context release failed:', err);
    }
  }

  /**
   * このページでは以後 WebGL を使いません（理由は最初の 1 件を保持）。全 WebGL セッションを破棄します。
   * @param {string} reason
   */
  function failWebGl(reason) {
    if (!webGl.failureReason) webGl.failureReason = reason;
    teardownWebGl();
  }

  function onWebGlContextLost() {
    // 復旧イベントが来ても自動では GPU に戻しません。
    failWebGl(WEBGL_CONTEXT_LOST_REASON);
    if (!state.isRunning && !state.roRunning && !pageDisposed) updateBackendReadout();
  }

  /** @param {number} generation */
  function assertWebGlCurrent(generation) {
    assertPageActive();
    if (generation === webGl.generation && webGl.gl?.isContextLost()) failWebGl(WEBGL_CONTEXT_LOST_REASON);
    if (generation !== webGl.generation) {
      throw webGl.failureReason ? new Error(webGl.failureReason) : webGlAbortError();
    }
  }

  /**
   * 小さな専用 canvas で WebGL 2 の能力を確認します（withWebGlGuard の内側で呼びます）。
   * 拡張の有無だけでなく、RGBA32F テクスチャを FBO に接続して FRAMEBUFFER_COMPLETE を確認します。
   * 半精度（RGBA16F）は診断として記録するだけで、採用条件にはしません。
   */
  function probeWebGl2() {
    const info = {
      webgl2: false,
      contextLost: false,
      maxTextureSize: 0,
      colorBufferFloat: false,
      colorBufferHalfFloat: false,
      rgba32fComplete: false,
      rgba16fComplete: false,
      reason: '',
    };
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    /** @type {WebGL2RenderingContext | null} */
    let gl = null;
    try {
      gl = canvas.getContext('webgl2', {
        alpha: false, antialias: false, depth: false, stencil: false, failIfMajorPerformanceCaveat: true,
      });
      if (!gl) {
        info.reason = 'このブラウザまたは端末では WebGL 2 を利用できません';
        return info;
      }
      const activeGl = gl;
      info.webgl2 = true;
      const isComplete = (internalFormat, type) => {
        const texture = activeGl.createTexture();
        const framebuffer = activeGl.createFramebuffer();
        try {
          activeGl.bindTexture(activeGl.TEXTURE_2D, texture);
          activeGl.texImage2D(activeGl.TEXTURE_2D, 0, internalFormat, 4, 4, 0, activeGl.RGBA, type, null);
          activeGl.bindFramebuffer(activeGl.FRAMEBUFFER, framebuffer);
          activeGl.framebufferTexture2D(activeGl.FRAMEBUFFER, activeGl.COLOR_ATTACHMENT0, activeGl.TEXTURE_2D, texture, 0);
          return activeGl.checkFramebufferStatus(activeGl.FRAMEBUFFER) === activeGl.FRAMEBUFFER_COMPLETE;
        } finally {
          activeGl.bindFramebuffer(activeGl.FRAMEBUFFER, null);
          activeGl.bindTexture(activeGl.TEXTURE_2D, null);
          activeGl.deleteFramebuffer(framebuffer);
          activeGl.deleteTexture(texture);
        }
      };
      info.maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 0;
      info.colorBufferFloat = Boolean(gl.getExtension('EXT_color_buffer_float'));
      info.colorBufferHalfFloat = Boolean(gl.getExtension('EXT_color_buffer_half_float'));
      info.rgba32fComplete = info.colorBufferFloat && isComplete(gl.RGBA32F, gl.FLOAT);
      info.rgba16fComplete = (info.colorBufferFloat || info.colorBufferHalfFloat) && isComplete(gl.RGBA16F, gl.HALF_FLOAT);
      info.contextLost = gl.isContextLost();
      if (info.contextLost) {
        info.reason = 'WebGL 2 コンテキストを確認中に喪失しました';
      } else if (info.maxTextureSize < WEBGL_MIN_TEXTURE_SIZE) {
        info.reason = `WebGL のテクスチャ上限 ${info.maxTextureSize} は必要な ${WEBGL_MIN_TEXTURE_SIZE} 未満です`;
      } else if (!info.colorBufferFloat) {
        info.reason = info.colorBufferHalfFloat || info.rgba16fComplete
          ? 'WebGL 2 で 32 bit 浮動小数テクスチャへ描画できません（半精度のみ対応のため不採用）'
          : 'WebGL 2 で浮動小数テクスチャへ描画できません（EXT_color_buffer_float なし）';
      } else if (!info.rgba32fComplete) {
        info.reason = 'WebGL 2 の 32 bit 浮動小数フレームバッファが不完全です（RGBA32F 描画不可）';
      }
      return info;
    } finally {
      try {
        gl?.getExtension('WEBGL_lose_context')?.loseContext();
      } catch {
        // 解放用拡張がない実装では canvas の縮小だけ行います
      }
      canvas.width = 0;
      canvas.height = 0;
    }
  }

  /** TensorFlow.js 4.22.0 を固定 URL から一度だけ読み込みます（ensureWebGlBackend の単一 Promise 内で呼びます）。 */
  async function loadTfjs() {
    if (typeof window.tf === 'undefined') {
      const script = document.createElement('script');
      script.src = TFJS_URL;
      script.async = true;
      let timer;
      try {
        await new Promise((resolve, reject) => {
          script.onload = () => resolve();
          script.onerror = () => reject(new Error('TensorFlow.js の読み込みに失敗しました（ネットワークまたは CDN）'));
          timer = setTimeout(() => reject(new Error('TensorFlow.js の読み込みがタイムアウトしました')), 45_000);
          document.head.appendChild(script);
        });
      } catch (err) {
        script.remove();
        throw err;
      } finally {
        clearTimeout(timer);
        script.onload = null;
        script.onerror = null;
      }
    }
    const tf = window.tf;
    const required = ['loadGraphModel', 'setBackend', 'ready', 'getBackend', 'backend', 'env', 'engine', 'tidy', 'tensor',
      'transpose', 'dispose', 'findBackendFactory', 'registerBackend', 'removeBackend'];
    if (tf?.version?.tfjs !== TFJS_VERSION || required.some((name) => typeof tf[name] !== 'function') ||
      typeof tf.io?.fromMemory !== 'function') {
      throw new Error(`TensorFlow.js ${TFJS_VERSION} の API を確認できませんでした（検出: ${tf?.version?.tfjs || '不明'}）`);
    }
    return tf;
  }

  /** @param {number} generation */
  async function initWebGlBackend(generation, signal) {
    // 安全網の記録後に、小さな専用コンテキストで能力を確認します。不足時は TF.js を取得しません。
    const probe = await withWebGlGuard('probe', signal, async () => probeWebGl2());
    webGl.probe = probe;
    assertWebGlCurrent(generation);
    if (probe.reason) throw new Error(probe.reason);

    showOverlay('TensorFlow.js（WebGL）を読み込んでいます', 'モバイル向けの WebGL 2 実行環境を準備中...', 0);
    const tf = await loadTfjs();
    assertWebGlCurrent(generation);

    await withWebGlGuard('backend', signal, async () => {
      if (!tf.findBackendFactory('webgl') && webGl.backendFactory) {
        tf.registerBackend('webgl', webGl.backendFactory, 2);
      }
      // バックエンド生成より前に設定します（FP16 強制・上限引上げ・WebGL1 は使いません）。
      tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 0);
      tf.env().set('WEBGL_CONV_IM2COL', false);
      // 4.22.0 のフェンスとタイマークエリは喪失後も待ち続けるため、転送 API 自体で同期します。
      tf.env().set('WEBGL_FENCE_API_ENABLED', false);
      tf.env().set('WEBGL_DISJOINT_QUERY_TIMER_EXTENSION_VERSION', 0);
      tf.env().set('WEBGL_FORCE_F16_TEXTURES', false);
      const activated = await tf.setBackend('webgl');
      assertWebGlCurrent(generation);
      await tf.ready();
      assertWebGlCurrent(generation);
      // CPU バックエンドへの暗黙の切替を成功扱いしないよう、実バックエンドと実コンテキストを再確認します。
      const gl = activated && tf.getBackend() === 'webgl' ? tf.backend()?.gpgpu?.gl : null;
      if (!gl) throw new Error('TensorFlow.js の WebGL バックエンドを初期化できませんでした');
      webGl.gl = gl;
      webGl.canvas = gl.canvas;
      webGl.canvas.addEventListener('webglcontextlost', onWebGlContextLost);
      const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');
      const context = {
        version: tf.env().getNumber('WEBGL_VERSION'),
        maxTextureSize: Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 0,
        renderFloat32: tf.env().getBool('WEBGL_RENDER_FLOAT32_ENABLED') === true,
        vendor: String(gl.getParameter(debugInfo ? debugInfo.UNMASKED_VENDOR_WEBGL : gl.VENDOR) || ''),
        renderer: String(gl.getParameter(debugInfo ? debugInfo.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || ''),
      };
      webGl.context = context;
      if (gl.isContextLost()) throw new Error(WEBGL_CONTEXT_LOST_REASON);
      if (context.version !== 2) throw new Error('TensorFlow.js が WebGL 2 を使用できません');
      if (context.maxTextureSize < WEBGL_MIN_TEXTURE_SIZE) {
        throw new Error(`WebGL のテクスチャ上限 ${context.maxTextureSize} は必要な ${WEBGL_MIN_TEXTURE_SIZE} 未満です`);
      }
      if (!context.renderFloat32) throw new Error('TensorFlow.js の WebGL バックエンドで 32 bit 浮動小数テクスチャへ描画できません');
    });
    assertWebGlCurrent(generation);
    webGl.ready = true;
  }

  /** WebGL バックエンドを単一 Promise で初期化します。失敗済みの初期化は繰り返しません。 */
  function ensureWebGlBackend(signal) {
    if (webGl.failureReason) return Promise.reject(new Error(webGl.failureReason));
    checkAbort(signal);
    if (!webGl.initPromise) {
      const generation = webGl.generation;
      webGl.initPromise = initWebGlBackend(generation, signal).catch((err) => {
        // ページ離脱で資源を解放した後に起きたエラーは中止として扱い、WebGL を無効化しません。
        assertWebGlCurrent(generation);
        checkAbort(signal);
        failWebGl(errorMessage(err));
        throw err;
      });
    }
    return webGl.initPromise;
  }

  /**
   * model.json の signature から、論理名に対応する入出力ノード名を解決します。
   * 末尾の ":0" だけを正規化し、番号や列挙順は仮定しません。欠損時はその段を WASM に退避させます。
   * @param {Stage} key
   * @param {{inputs?: Record<string, {name?: string, dtype?: string}>, outputs?: Record<string, {name?: string, dtype?: string}>} | undefined} signature
   */
  function resolveWebGlSignature(key, signature) {
    const strip = (name) => (typeof name === 'string' ? name.replace(/:0$/, '') : '');
    const dtypes = { float32: 'DT_FLOAT', int32: 'DT_INT32' };
    const resolve = (entries, kind, logicalName, type) => {
      const entry = Object.entries(entries || {}).find(([name]) => strip(name) === logicalName)?.[1];
      const node = strip(entry?.name);
      if (!node || entry.dtype !== dtypes[type]) {
        throw new Error(`${STAGE_LABELS[key]}の TF.js モデル署名に${kind} ${logicalName}（${type}）がありません`);
      }
      return node;
    };
    const inputs = {};
    const outputs = {};
    for (const [name, type] of Object.entries(WEBGL_IO[key].inputs)) inputs[name] = resolve(signature?.inputs, '入力', name, type);
    for (const name of WEBGL_IO[key].outputs) outputs[name] = resolve(signature?.outputs, '出力', name, 'float32');
    if (new Set(Object.values(outputs)).size !== WEBGL_IO[key].outputs.length) {
      throw new Error(`${STAGE_LABELS[key]}の TF.js モデル署名の出力ノードが重複しています`);
    }
    return { inputs, outputs };
  }

  /**
   * model.json（1 回だけ取得）と重み shard を、危険操作の保護区間の外で取得します。
   * 通信の失敗は捕捉済みエラーとして扱い、クラッシュ検知の対象にしません。
   * @param {Stage} key
   */
  async function fetchWebGlModelFiles(key, label, basePct, spanPct, signal) {
    const dir = TFJS_MODEL_DIRS[key];
    const manifest = await download(`${dir}model.json`, `${label} の TF.js model.json`, signal, (r) => r.json());
    checkAbort(signal);
    if (manifest?.format !== 'graph-model' || !manifest.modelTopology || !Array.isArray(manifest.weightsManifest)) {
      throw new Error(`${label} の TF.js model.json が不正です`);
    }
    const names = resolveWebGlSignature(key, manifest.signature);
    const paths = manifest.weightsManifest.flatMap((group) => group.paths);
    /** @type {ArrayBuffer[]} */
    const buffers = new Array(paths.length);
    let next = 0;
    let done = 0;
    let bytes = 0;
    const worker = async (groupSignal) => {
      while (next < paths.length) {
        checkAbort(groupSignal);
        const index = next++;
        const file = paths[index];
        buffers[index] = await download(`${dir}${file}`, `${label} の TF.js モデル (${file})`, groupSignal, (r) => r.arrayBuffer());
        checkAbort(groupSignal);
        bytes += buffers[index].byteLength;
        done++;
        showOverlay(
          `${label} をダウンロードしています（WebGL 用）`,
          `${(bytes / 1e6).toFixed(1)} MB（${done} / ${paths.length} ファイル）`,
          basePct + spanPct * (done / paths.length)
        );
      }
    };
    await downloadGroup(signal, Array(Math.min(4, paths.length)).fill(worker));
    return { manifest, names, buffers };
  }

  /**
   * 1 段分の TF.js GraphModel を読み込み、解放可能な段別アダプターを返します。
   * @param {Stage} key
   */
  async function loadWebGlStage(key, label, basePct, spanPct, signal) {
    const generation = webGl.generation;
    const tf = window.tf;
    const { manifest, names, buffers } = await fetchWebGlModelFiles(key, label, basePct, spanPct, signal);
    assertWebGlCurrent(generation);
    showOverlay(`${label} を WebGL で初期化しています`, '重みを展開中...', basePct + spanPct);
    const model = await withWebGlGuard(
      key, signal,
      () => loadGraphModelFromMemory(tf, manifest, buffers, generation),
      disposeTfModel
    );
    let released = false;
    return {
      isWebGl: true,
      /** @param {Record<string, CpuInput>} feeds */
      run: (feeds) => runWebGlModel(key, model, names, generation, feeds),
      release() {
        if (released) return;
        released = true;
        disposeTfModel(model);
      },
    };
  }

  /**
   * @param {{modelTopology: object, format: string, generatedBy?: string, convertedBy?: string, signature: object, userDefinedMetadata?: object, weightsManifest: {weights: object[]}[]}} manifest
   * @param {ArrayBuffer[]} buffers
   * @param {number} generation
   */
  async function loadGraphModelFromMemory(tf, manifest, buffers, generation) {
    let model = null;
    try {
      model = await tf.loadGraphModel(tf.io.fromMemory({
        modelTopology: manifest.modelTopology,
        format: manifest.format,
        generatedBy: manifest.generatedBy,
        convertedBy: manifest.convertedBy,
        signature: manifest.signature,
        userDefinedMetadata: manifest.userDefinedMetadata,
        weightSpecs: manifest.weightsManifest.flatMap((group) => group.weights),
        weightData: buffers,
      }));
    } finally {
      // 読込中にページ離脱・コンテキスト喪失が起きた場合は、遅れて到着したモデルを解放して中止します。
      try {
        assertWebGlCurrent(generation);
      } catch (err) {
        disposeTfModel(model);
        throw err;
      }
    }
    return model;
  }

  /**
   * 論理出力名ごとの最終形状（NCHW）と、TF.js 出力からの転置要否を返します。
   * @param {Stage} key
   * @param {Record<string, CpuInput>} feeds
   */
  function expectedOutputs(key, feeds) {
    if (key === 'det') {
      const [, , padH, padW] = feeds.images.dims;
      const fh = padH / DET_STRIDE;
      const fw = padW / DET_STRIDE;
      return {
        hm_logits: { shape: [1, 1, fh, fw], fromNhwc: true },
        wh: { shape: [1, 2, fh, fw], fromNhwc: false },
        off: { shape: [1, 2, fh, fw], fromNhwc: true },
        feat: { shape: [1, 256, fh, fw], fromNhwc: false },
      };
    }
    if (key === 'charGnn') {
      const n = feeds.roi_pooled.dims[0];
      return {
        char_h: { shape: [n, 256], fromNhwc: false },
        next_logits: { shape: [n, KNN_K + 1], fromNhwc: false },
      };
    }
    const m = feeds.col_geo.dims[0];
    return {
      col_trans_logits: { shape: [m + 1, m + 1], fromNhwc: false },
      col_order_a: { shape: [m, m], fromNhwc: false },
    };
  }

  /** @param {Float32Array} data */
  function isAllFinite(data) {
    let acc = 0;
    for (let i = 0; i < data.length; i++) acc += data[i] * 0;
    return acc === 0;
  }

  function validateOutputData(data, shape, label) {
    if (!(data instanceof Float32Array) || data.length !== shape.reduce((a, b) => a * b, 1)) {
      throw new Error(`${label} を読み戻せませんでした`);
    }
    if (!isAllFinite(data)) throw new Error(`${label} に非有限値が含まれています`);
  }

  // ORT の実データを一度だけ読み戻す。特徴マップは複製せず元のテンソルと共に渡す。
  async function validateOrtOutputs(key, feeds, outputs, signal) {
    const expected = expectedOutputs(key, feeds);
    for (const [name, { shape }] of Object.entries(expected)) {
      const tensor = outputs[name];
      const label = `${STAGE_LABELS[key]}の ${state.backends[key]} 出力 ${name}`;
      if (tensor?.type !== 'float32' || !Array.isArray(tensor.dims) || tensor.dims.length !== shape.length ||
          tensor.dims.some((d, axis) => d !== shape[axis])) {
        throw new Error(`${label} の型または形状が不正です（期待 [${shape}]）`);
      }
      // ORT は読み戻し中に location を cpu に変える。元の GPU 資源は RoI 処理前に解放する。
      const location = tensor.location;
      const data = await tensor.getData();
      checkAbort(signal);
      validateOutputData(data, shape, label);
      outputs[name] = { dims: shape, location, getData: () => data, dispose: () => disposeTensor(tensor) };
    }
  }

  /**
   * TF.js WebGL で 1 段を実行し、全出力を CPU へ読み戻して ORT と同じ契約
   * （dims / getData() / dispose()）の出力として返します。読み戻した配列は複製せず所有権ごと渡します。
   * @param {Stage} key
   * @param {{executeAsync(inputs: object, outputs: string[]): Promise<object>}} model
   * @param {{inputs: Record<string, string>, outputs: Record<string, string>}} names
   * @param {number} generation
   * @param {Record<string, CpuInput>} feeds
   */
  async function runWebGlModel(key, model, names, generation, feeds) {
    const tf = window.tf;
    assertWebGlCurrent(generation);
    if (tf.getBackend() !== 'webgl') throw new Error('TensorFlow.js が WebGL 以外のバックエンドへ切り替わりました');
    const expected = expectedOutputs(key, feeds);
    const outputNames = WEBGL_IO[key].outputs;
    const outputs = {};
    let inputs = null;
    let results = [];
    try {
      // tidy は同期のテンソル生成・転置にだけ使います（executeAsync と data() は囲みません）。
      inputs = tf.tidy(() => {
        const map = {};
        for (const name of Object.keys(WEBGL_IO[key].inputs)) {
          const feed = feeds[name];
          const tensor = tf.tensor(feed.data, feed.dims, feed.type);
          map[names.inputs[name]] = key === 'det' ? tf.transpose(tensor, [0, 2, 3, 1]) : tensor;
        }
        return map;
      });
      // 実行が途中で失敗しても中間テンソルが GPU に残らないよう、エンジンのスコープで囲みます。
      const engine = tf.engine();
      let raw;
      engine.startScope('kuzushiji-webgl-run');
      try {
        raw = await model.executeAsync(inputs, outputNames.map((name) => names.outputs[name]));
      } finally {
        engine.endScope(raw);
      }
      results = Array.isArray(raw) ? raw : [raw];
      assertWebGlCurrent(generation);
      disposeTfSafely(inputs);
      inputs = null;
      if (results.length !== outputNames.length) {
        throw new Error(`${STAGE_LABELS[key]}の WebGL 出力数が不正です（${results.length}）`);
      }
      for (let i = 0; i < outputNames.length; i++) {
        const name = outputNames[i];
        const { shape, fromNhwc } = expected[name];
        const rawShape = fromNhwc ? [shape[0], shape[2], shape[3], shape[1]] : shape;
        let tensor = results[i];
        if (tensor?.dtype !== 'float32' || tensor.shape.length !== rawShape.length ||
          tensor.shape.some((d, axis) => d !== rawShape[axis])) {
          throw new Error(`${STAGE_LABELS[key]}の WebGL 出力 ${name} の型または形状が不正です（${tensor?.dtype} [${tensor?.shape}]、期待 [${rawShape}]）`);
        }
        if (fromNhwc) {
          const source = tensor;
          results[i] = tf.tidy(() => tf.transpose(source, [0, 3, 1, 2]));
          source.dispose();
          tensor = results[i];
        }
        const data = await tensor.data();
        // GPU 側は読み戻し直後に解放します（feat は約 75 MiB）。
        tensor.dispose();
        results[i] = null;
        assertWebGlCurrent(generation);
        validateOutputData(data, shape, `${STAGE_LABELS[key]}の WebGL 出力 ${name}`);
        outputs[name] = {
          dims: shape,
          location: 'cpu',
          ownsData: true,
          data,
          async getData() { return this.data; },
          dispose() { this.data = null; },
        };
      }
      return outputs;
    } catch (err) {
      Object.values(outputs).forEach(disposeTensor);
      // ページ離脱・コンテキスト喪失で資源を解放した後のエラーは、その原因（中止または喪失）として報告します。
      assertWebGlCurrent(generation);
      throw err;
    } finally {
      disposeTfSafely(inputs);
      disposeTfSafely(results.filter(Boolean));
    }
  }

  /**
   * 捕捉した WebGL 実行エラーが、コンテキスト喪失・GPU メモリ不足・バックエンド異常に当たる場合は
   * WebGL 全体を無効化します（該当段以降は WASM）。
   * @param {unknown} err
   */
  function escalateWebGlFailure(err) {
    if (webGl.failureReason) return;
    const gl = webGl.gl;
    const message = errorMessage(err);
    if (gl?.isContextLost()) failWebGl(WEBGL_CONTEXT_LOST_REASON);
    else if ((gl && gl.getError() === gl.OUT_OF_MEMORY) || /out of memory|context lost/i.test(message)) {
      failWebGl(`WebGL の GPU メモリ不足または動作異常のため、以後は WASM（CPU）で実行します（${message}）`);
    } else if (webGl.ready && window.tf?.getBackend() !== 'webgl') {
      failWebGl('TensorFlow.js の WebGL バックエンドが無効になったため、以後は WASM（CPU）で実行します');
    }
  }

  async function createOrtWasmSessionFor(key, label, basePct, spanPct, signal, overlayDetail) {
    checkAbort(signal);
    await ensureOrtLoaded('ort.wasm.min.js', signal);
    checkAbort(signal);
    const bytes = await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct, signal);
    checkAbort(signal);
    showOverlay(`${label} を WASM（CPU）で初期化しています`, overlayDetail, 98);
    const session = await createWasmSession(bytes);
    releasePreloadedWasmBinary();
    if (signal.aborted || pageDisposed) {
      await releaseSession(session);
      checkAbort(signal);
      assertPageActive();
    }
    return session;
  }

  /**
   * モバイルの 1 段分のセッションを用意します。WebGL を使えない・失敗した場合は理由を記録して ORT WASM に退避します。
   * @param {Stage} key
   */
  async function createMobileSession(key, label, basePct, spanPct, signal) {
    if (ENV.isIOS && ENV.iosWebgpuDefault && key !== 'det') {
      const session = await createOrtWasmSessionFor(key, label, basePct, spanPct, signal, 'iOS WebGPU 経路の Stage 2/3 は WASM で実行します。');
      state.backends[key] = 'wasm';
      state.fallbackReasons[key] = '';
      return session;
    }
    let reason = !ENV.allowWebGl ? (ENV.isIOS ? (ENV.iosWebgpuPinReason || IOS_WASM_REASON) : ENV.webGpuDisabledReason)
      : webGl.pinned ? webGl.pinNote
      : (ENV.webGlDisabledReason || webGl.failureReason || webGl.stageBlocked[key]);
    if (!reason) {
      try {
        await ensureWebGlBackend(signal);
        checkAbort(signal);
        const session = await loadWebGlStage(key, label, basePct, spanPct, signal);
        state.backends[key] = 'webgl';
        state.fallbackReasons[key] = '';
        return session;
      } catch (err) {
        checkAbort(signal);
        escalateWebGlFailure(err);
        reason = webGl.pinned ? webGl.pinNote : (webGl.failureReason || errorMessage(err));
        // 同じ原因でこの段の WebGL を再び試さないよう記録します。
        if (!webGl.failureReason) webGl.stageBlocked[key] = reason;
        console.warn(`[kuzushiji-demo] WebGL init failed for ${key}, falling back to WASM:`, err);
      }
    }
    let session;
    try {
      session = await createOrtWasmSessionFor(key, label, basePct, spanPct, signal, 'モデルを準備中...');
    } catch (err) {
      checkAbort(signal);
      throw new Error(`${label}（${reason} / WASM: ${errorMessage(err)}）`);
    }
    state.backends[key] = 'wasm';
    state.fallbackReasons[key] = ENV.iosWasmDefault ? '' : reason;
    return session;
  }

  async function createWasmSession(bytes) {
    assertPageActive();
    const options = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    if (ENV.isMobile) {
      Object.assign(options, { enableCpuMemArena: false, enableMemPattern: false, executionMode: 'sequential' });
    }
    try {
      return await ortRuntime.InferenceSession.create(bytes, options);
    } catch (err) {
      resetUnusedOrt();
      throw err;
    }
  }

  async function createSessionWithFallback(bytes, key, label, webGpuProbe, signal) {
    assertPageActive();
    let reason = webGpuProbe.reason || webGpuFailureReason;
    if (webGpuProbe.available && webGpuDevice && !webGpuFailureReason) {
      try {
        showOverlay(`${label} を WebGPU で初期化しています`, 'シェーダと重みを準備中...', 96);
        try {
          const env = ortRuntime.env?.webgpu;
          if (env) {
            env.device = webGpuDevice;
            env.validateInputContent = false;
          }
        } catch (err) {
          console.warn('[kuzushiji-demo] WebGPU の環境設定を変更できませんでした:', err);
        }
        const session = await ortRuntime.InferenceSession.create(bytes, {
          executionProviders: [{ name: 'webgpu', device: webGpuDevice }],
          graphOptimizationLevel: 'all',
        });
        if (webGpuFailureReason || pageDisposed || signal.aborted) {
          await releaseSession(session);
          checkAbort(signal);
          assertPageActive();
          throw new Error(webGpuFailureReason);
        }
        state.backends[key] = 'webgpu';
        state.fallbackReasons[key] = '';
        releasePreloadedWasmBinary();
        return session;
      } catch (err) {
        assertPageActive();
        checkAbort(signal);
        reason = errorMessage(err);
        if (resetUnusedOrt()) {
          webGpuFailureReason = reason;
          maybeDestroyUnusedWebGpuDevice();
          await ensureOrtLoaded('ort.wasm.min.js', signal);
          checkAbort(signal);
        }
        console.warn(`[kuzushiji-demo] WebGPU init failed for ${key}, falling back to WASM:`, err);
      }
    }
    showOverlay(`${label} を WASM（CPU）で初期化しています`, 'モデルを準備中...', 98);
    const session = await createWasmSession(bytes);
    releasePreloadedWasmBinary();
    state.backends[key] = 'wasm';
    state.fallbackReasons[key] = reason;
    maybeDestroyUnusedWebGpuDevice();
    return session;
  }

  const MODEL_LOAD = {
    det: { label: '検出モデル（Stage 1）', basePct: 0, spanPct: 76 },
    charGnn: { label: '文字 GNN（Stage 2）', basePct: 76, spanPct: 12 },
    colTf: { label: '列 Transformer（Stage 3）', basePct: 88, spanPct: 8 },
  };

  async function ensureSession(key, signal) {
    checkAbort(signal);
    if (state.sessions[key]) return state.sessions[key];
    if (!state.sessionPromises[key]) {
      state.sessionPromises[key] = (async () => {
        const { label, basePct, spanPct } = MODEL_LOAD[key];
        setStatus('loading', 'モデル読込中...');
        showOverlay(`${label} を読み込んでいます`, '実行環境とモデルデータを準備中...', basePct);
        if (ENV.isMobile) {
          // モバイルは WebGPU を参照せず、許可された場合だけ WebGL を試します。
          const mobileSession = await createMobileSession(key, label, basePct, spanPct, signal);
          if (signal.aborted) {
            await releaseSession(mobileSession);
            checkAbort(signal);
          }
          state.sessions[key] = mobileSession;
          updateBackendReadout();
          return mobileSession;
        }
        const webGpuProbe = await probeWebGpuOnce(signal);
        checkAbort(signal);
        const gpu = webGpuProbe.available && webGpuDevice && !webGpuFailureReason;
        try {
          await ensureOrtLoaded(gpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js', signal);
        } catch (error) {
          checkAbort(signal);
          if (!gpu || ortScriptTimedOut) throw error;
          webGpuFailureReason = `WebGPU 実行環境の取得失敗: ${errorMessage(error)}`;
          maybeDestroyUnusedWebGpuDevice();
          await ensureOrtLoaded('ort.wasm.min.js', signal);
        }
        checkAbort(signal);
        const bytes = await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct, signal);
        checkAbort(signal);
        const session = await createSessionWithFallback(bytes, key, label, webGpuProbe, signal);
        if (pageDisposed || signal.aborted) {
          await releaseSession(session);
          checkAbort(signal);
          assertPageActive();
        }
        state.sessions[key] = session;
        if (!ENV.isMobile && key !== 'det' && state.backends[key] === 'webgpu') state.modelBytes[key] = bytes;
        updateBackendReadout();
        return session;
      })().finally(() => {
        state.sessionPromises[key] = null;
      });
    }
    return state.sessionPromises[key];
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

  /**
   * CPU 入力記述子を ORT のテンソルへ変換します（ORT 経路でだけ呼びます）。
   * @param {Record<string, CpuInput>} feeds
   */
  function toOrtFeeds(feeds) {
    const ortFeeds = {};
    for (const [name, feed] of Object.entries(feeds)) {
      ortFeeds[name] = new ortRuntime.Tensor(feed.type, feed.data, feed.dims);
    }
    return ortFeeds;
  }

  /**
   * @param {Stage} key
   * @param {Record<string, CpuInput>} feeds 段の再試行が終わるまで呼び出し側が保持する CPU 入力
   */
  async function runSessionWithFallback(key, signal, operation, feeds, readOutputs, cleanupResult = null) {
    checkAbort(signal);
    const session = state.sessions[key] || await ensureSession(key, signal);
    checkAbort(signal);
    const run = async (activeSession) => {
      checkAbort(signal);
      const started = performance.now();
      const ortFeeds = activeSession.isWebGl ? null : toOrtFeeds(feeds);
      let outputs = {};
      try {
        outputs = await activeSession.run(ortFeeds || feeds);
        checkAbort(signal);
        if (ortFeeds) await validateOrtOutputs(key, feeds, outputs, signal);
        return await readOutputs(outputs, performance.now() - started);
      } finally {
        Object.values(outputs).forEach(disposeTensor);
        if (ortFeeds) Object.values(ortFeeds).forEach(disposeTensor);
      }
    };
    const attemptStart = performance.now();
    if (session.isWebGl) return runWebGlStageWithFallback(key, signal, session, run, cleanupResult, operation, attemptStart);
    if (state.backends[key] !== 'webgpu') return run(session);

    try {
      if (webGpuFailureReason) throw new Error(webGpuFailureReason);
      const result = await run(session);
      if (pageDisposed || webGpuFailureReason) {
        cleanupResult?.(result);
        assertPageActive();
        throw new Error(webGpuFailureReason);
      }
      return result;
    } catch (err) {
      checkAbort(signal);
      assertPageActive();
      operation.failedAttemptMs += performance.now() - attemptStart;
      const msg = webGpuFailureReason || errorMessage(err);
      console.warn(`[kuzushiji-demo] WebGPU run() failed for ${key}, retrying on WASM:`, err);
      state.sessions[key] = null;
      state.backends[key] = null;
      await releaseSession(session);
      maybeDestroyUnusedWebGpuDevice();
      checkAbort(signal);
      assertPageActive();
      const wasmSession = await measureSetup(operation, async () => {
        const { label, basePct, spanPct } = MODEL_LOAD[key];
        const bytes = (key === 'det' ? null : state.modelBytes[key]) ??
          await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct, signal);
        checkAbort(signal);
        if (key !== 'det') state.modelBytes[key] = null;
        showOverlay(`${label} を WASM（CPU）で初期化しています`, 'WebGPU エラーのため WASM で再試行します。');
        return createWasmSession(bytes);
      });
      if (pageDisposed || signal.aborted) {
        await releaseSession(wasmSession);
        checkAbort(signal);
        assertPageActive();
      }
      state.sessions[key] = wasmSession;
      state.backends[key] = 'wasm';
      state.fallbackReasons[key] = `WebGPU 推論時エラー: ${msg}`;
      maybeDestroyUnusedWebGpuDevice();
      updateBackendReadout();
      return run(wasmSession);
    }
  }

  /**
   * WebGL の 1 段（推論＋全出力の読み戻し）を保護区間内で実行します。失敗時は該当モデルを破棄し、
   * 保持中の同じ CPU 入力で WASM を 1 回だけ実行します（前段は再実行せず、再帰的な切替もしません）。
   * @param {Stage} key
   */
  async function runWebGlStageWithFallback(key, signal, session, run, cleanupResult, operation, attemptStart) {
    let webGlMessage;
    try {
      if (webGl.failureReason) throw new Error(webGl.failureReason);
      return await withWebGlGuard(key, signal, () => run(session), (res) => cleanupResult?.(res));
    } catch (err) {
      checkAbort(signal);
      escalateWebGlFailure(err);
      operation.failedAttemptMs += performance.now() - attemptStart;
      webGlMessage = webGl.failureReason || errorMessage(err);
      console.warn(`[kuzushiji-demo] WebGL run failed for ${key}, retrying on WASM:`, err);
    }
    if (state.sessions[key] === session) {
      state.sessions[key] = null;
      state.backends[key] = null;
      session.release();
    }
    if (!webGl.failureReason) webGl.stageBlocked[key] = webGlMessage;
    const { label, basePct, spanPct } = MODEL_LOAD[key];
    state.fallbackReasons[key] = `WebGL 推論時エラー: ${webGlMessage}`;
    try {
      const wasmSession = await measureSetup(operation, () =>
        createOrtWasmSessionFor(key, label, basePct, spanPct, signal, 'WebGL エラーのため WASM で再試行します。'));
      state.sessions[key] = wasmSession;
      state.backends[key] = 'wasm';
      updateBackendReadout();
      return await run(wasmSession);
    } catch (wasmErr) {
      checkAbort(signal);
      throw new Error(`${STAGE_LABELS[key]}を実行できませんでした（WebGL: ${webGlMessage} / WASM: ${errorMessage(wasmErr)}）`);
    }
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

    /** @type {CpuInput} */
    const input = { type: 'float32', data, dims: [1, 3, padH, padW] };
    return { input, origW, origH, newW, newH, padW, padH, scale };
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

  /** @typedef {'skipped'|'completed'|'failed'|'reused'} StageResult */
  /** @typedef {{started: number, setupMs: number, failedAttemptMs: number, reused: boolean, stages: Record<Stage, StageResult>}} Operation */
  /** @param {boolean} reused @returns {Operation} */
  function beginOperation(reused) {
    state.operationId++;
    state.stageTimingsMs = { enc1: null, enc2: null, fpnHead: null, roiAlign: null, charGnn: null, colTf: null };
    return {
      started: performance.now(), setupMs: 0, failedAttemptMs: 0, reused,
      stages: { det: reused ? 'reused' : 'skipped', charGnn: 'skipped', colTf: 'skipped' },
    };
  }

  /** @template T @param {Operation} operation @param {() => Promise<T>} prepare */
  async function measureSetup(operation, prepare) {
    const start = performance.now();
    try {
      return await prepare();
    } finally {
      operation.setupMs += performance.now() - start;
    }
  }

  /** @param {Stage} key @param {AbortSignal} signal @param {Operation} operation */
  async function prepareStage(key, signal, operation) {
    operation.stages[key] = 'failed';
    showOverlay(`${STAGE_LABELS[key]}モデルを準備しています`, '初回はモデルの取得と初期化に時間がかかります。');
    await measureSetup(operation, () => ensureSession(key, signal));
    checkAbort(signal);
    showOverlay(`${STAGE_LABELS[key]}モデルを実行しています`, '処理が終わるまでお待ちください。');
  }

  async function executeReadingOrder(activeBoxes, activeRoiSlice, newW, newH, signal, operation) {
    const n = activeBoxes.length;
    const breakdown = { knnMs: 0, charGnnMs: null, chainsMs: 0, colInMs: 0, colTfMs: null, beamMs: 0 };

    if (n === 0) {
      return { orderedDetections: [], columns: [], breakdown };
    }
    if (n === 1) {
      const only = { ...activeBoxes[0], order: 1, col: 1, posInCol: 1, colSize: 1 };
      return { orderedDetections: [only], columns: [[0]], breakdown };
    }

    await prepareStage('charGnn', signal, operation);
    checkAbort(signal);

    // 1. JS k-NN graph & character geometric features
    const tKnn0 = performance.now();
    const graph = RO.buildCharGraphAndGeo(activeBoxes, newW, newH, KNN_K);
    breakdown.knnMs = performance.now() - tKnn0;

    // 2. Stage 2: Char GNN ONNX
    /** @type {Record<string, CpuInput>} */
    const charFeeds = {
      roi_pooled: { type: 'float32', data: new Float32Array(activeRoiSlice), dims: [n, ROI_DIM] },
      node_geo: { type: 'float32', data: graph.nodeGeo, dims: [n, 67] },
      knn_idx: { type: 'int32', data: graph.knnIdx, dims: [n, KNN_K] },
      knn_valid_f: { type: 'float32', data: graph.knnValidF, dims: [n, KNN_K] },
      edge_attr: { type: 'float32', data: graph.edgeAttr, dims: [n, KNN_K, 10] },
    };
    const { charHData, nextLogitsData } = await runSessionWithFallback('charGnn', signal, operation, charFeeds, async (outputs, runMs) => {
      const start = performance.now();
      const charHData = await copyAndDisposeOutput(signal, outputs, 'char_h');
      const nextLogitsData = await copyAndDisposeOutput(signal, outputs, 'next_logits');
      breakdown.charGnnMs = runMs + performance.now() - start;
      state.stageTimingsMs.charGnn = breakdown.charGnnMs;
      return { charHData, nextLogitsData };
    });
    checkAbort(signal);
    operation.stages.charGnn = 'completed';

    // 3. JS Character chain decoding
    const tCh0 = performance.now();
    const chains = RO.decodeCharChains(nextLogitsData, graph.knnIdx, graph.knnValidF, n, KNN_K, MIN_LINK_PROB);
    breakdown.chainsMs = performance.now() - tCh0;

    const m = chains.length;
    let colOrder;
    if (m <= 1) {
      colOrder = m === 1 ? [0] : [];
    } else {
      await prepareStage('colTf', signal, operation);
      checkAbort(signal);

      // 4. JS Column geometric inputs
      const tCi0 = performance.now();
      const ci = RO.buildColumnInputs(chains, activeBoxes, newW, newH);
      breakdown.colInMs = performance.now() - tCi0;

      // 5. Stage 3: Column Pooling + Column Transformer ONNX
      /** @type {Record<string, CpuInput>} */
      const colFeeds = {
        char_h: { type: 'float32', data: charHData, dims: [n, 256] },
        member_mask_f: { type: 'float32', data: ci.memberMaskF, dims: [m, n] },
        col_start_idx: { type: 'int32', data: ci.colStartIdx, dims: [m] },
        col_end_idx: { type: 'int32', data: ci.colEndIdx, dims: [m] },
        col_geo: { type: 'float32', data: ci.colGeo, dims: [m, 67] },
        pair_feat: { type: 'float32', data: ci.pairFeat, dims: [m, m, 8] },
        trans_keep_mask: { type: 'float32', data: ci.transKeepMask, dims: [m + 1, m + 1] },
      };
      const { colTransData, colOrderAData } = await runSessionWithFallback('colTf', signal, operation, colFeeds, async (outputs, runMs) => {
        const start = performance.now();
        const colTransData = await copyAndDisposeOutput(signal, outputs, 'col_trans_logits');
        const colOrderAData = await copyAndDisposeOutput(signal, outputs, 'col_order_a');
        breakdown.colTfMs = runMs + performance.now() - start;
        state.stageTimingsMs.colTf = breakdown.colTfMs;
        return { colTransData, colOrderAData };
      });
      checkAbort(signal);
      operation.stages.colTf = 'completed';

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

  function webGlDiagnostics() {
    return {
      allowed: ENV.allowWebGl,
      ready: webGl.ready,
      pinned: webGl.pinned,
      failureReason: webGl.failureReason,
      stageBlocked: { ...webGl.stageBlocked },
      probe: webGl.probe ? { ...webGl.probe } : null,
      context: webGl.context ? { ...webGl.context } : null,
      tfjsVersion: window.tf?.version?.tfjs || null,
      tfjsBackend: window.tf?.getBackend?.() || null,
    };
  }

  function runtimeDiagnostics() {
    return {
      guardState: null,
      webGpuFailureReason,
      webGl: webGlDiagnostics(),
      webGlGuardState: { pin: readWebGlPin().record, inflight: collectWebGlInflights().entries.map((e) => e.record) },
      sessions: [
        ...STAGES.filter((key) => state.sessions[key]),
        ...Object.keys(iosWebGpu.sessions)
          .filter((key) => iosWebGpu.sessions[key])
          .map((key) => `iosWebGpu:${key}`),
      ],
    };
  }

  function currentRuntime() {
    return {
      ...runtimeDiagnostics(),
      busy: isImageBusy(),
      activeWebGlStage: activeWebGlOp?.stage ?? null,
      memory: webGl.ready ? window.tf.memory() : null,
    };
  }

  /** @param {number} thresh @param {Operation} operation */
  function updateMetricsAndTelemetry(thresh, operation) {
    const page = state.cachedPage;
    if (!page) return;
    const n = state.currentDetections.length;
    const m = state.currentColumns.length;
    const hasOrder = state.readingOrderAvailable && m > 0 && (n === 0 || state.currentDetections[0].order !== null);

    el.metricCount.textContent = hasOrder
      ? `${n.toLocaleString('ja-JP')} 字 / ${m.toLocaleString('ja-JP')} 列`
      : `${n.toLocaleString('ja-JP')} 字`;

    const b = state.lastRoTiming;
    const totalMs = performance.now() - operation.started;
    const roMs = b ? b.knnMs + (b.charGnnMs ?? 0) + b.chainsMs + b.colInMs + (b.colTfMs ?? 0) + b.beamMs : null;
    const detMs = operation.reused ? 0 : page.detInferMs + page.roiAllMs + page.preprocessMs;
    const computeMs = roMs === null ? null : detMs + roMs;
    el.metricInferMs.textContent = `${Math.round(totalMs).toLocaleString('ja-JP')} ms`;

    /** @param {Stage} key */
    const tag = (key) => state.backends[key] === 'webgpu' ? 'GPU' : state.backends[key] === 'webgl' ? 'WebGL' : 'WASM';
    /** @param {Stage} key @param {number | null} ms */
    const stageTime = (key, ms) => ms == null ? '未実行' : `${Math.round(ms)} ms [${tag(key)}]`;
    const stage1Detail = state.stage1Provider === 'ios-webgpu-fp16-split3'
      ? [
          `enc1 ${state.stageTimingsMs.enc1 == null ? '未実行' : `${Math.round(state.stageTimingsMs.enc1)} ms [WebGPU]`}`,
          `enc2 ${state.stageTimingsMs.enc2 == null ? '未実行' : `${Math.round(state.stageTimingsMs.enc2)} ms [WebGPU]`}`,
          `FPN・Head ${state.stageTimingsMs.fpnHead == null ? '未実行' : `${Math.round(state.stageTimingsMs.fpnHead)} ms [WebGPU]`}`,
        ].join(' / ')
      : `検出 ${stageTime('det', page.detInferMs)}`;
    const detDetail = operation.reused ? '検出・RoI 再利用' :
      `${stage1Detail} / RoIAlign ${stageTime('det', state.stageTimingsMs.roiAlign ?? page.roiAllMs)}`;
    const roDetail = b ? `文字GNN ${stageTime('charGnn', b.charGnnMs)} / 列TF ${stageTime('colTf', b.colTfMs)}` : '読み順 未完';
    const retry = operation.failedAttemptMs > 0 ? ` / 退避前の試行 ${Math.round(operation.failedAttemptMs)} ms` : '';
    const setup = `取得・初期化 ${Math.round(operation.setupMs)} ms${retry}`;
    el.metricInferMs.title = `今回の経過 ${el.metricInferMs.textContent} / ${setup} / ${detDetail} / ${roDetail}`;
    const inputDetail = `入力 ${page.newW}×${page.newH}px（パッド ${page.padW}×${page.padH}px）`;
    el.timingBreakdown.textContent =
      `内訳: ${inputDetail} / ${detDetail} / ${roDetail} / ${setup} / 計算 ${computeMs === null ? '未完' : `${Math.round(computeMs)} ms`}`;
    el.timingBreakdown.title = el.metricInferMs.title;
    el.metricTensor.textContent = `${page.padW}×${page.padH}`;
    const snapshot = {
      imageId: state.imageId,
      operationId: state.operationId,
      setupMs: operation.setupMs,
      failedAttemptMs: operation.failedAttemptMs,
      computeMs,
      reusedDetection: operation.reused,
      stages: { ...operation.stages },
      env: { ...ENV },
      backend: state.backends.det,
      backends: { ...state.backends },
      fallbackReasons: { ...state.fallbackReasons },
      loadedOrtBundle: state.loadedOrtBundle,
      stage1Provider: state.stage1Provider,
      inputPadShape: state.inputPadShape ? [...state.inputPadShape] : null,
      iosWebgpuPinnedWasm: iosWebGpu.pinned || ENV.iosWebgpuPinnedWasm,
      stageTimingsMs: { ...state.stageTimingsMs },
      ...runtimeDiagnostics(),
      orderedBoxes: state.currentDetections.map(({ order, col, x, y, w, h, score }) => ({ order, col, x, y, w, h, score })),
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
      readingOrderMs: roMs === null ? null : Math.round((roMs + (operation.reused ? 0 : page.roiAllMs)) * 10) / 10,
      totalInferMs: Math.round(totalMs * 10) / 10,
      readingOrderBreakdown: state.lastRoTiming
        ? {
            roiAllMs: Math.round(page.roiAllMs * 10) / 10,
            knnMs: Math.round(state.lastRoTiming.knnMs * 10) / 10,
            charGnnMs: state.lastRoTiming.charGnnMs === null ? null : Math.round(state.lastRoTiming.charGnnMs * 10) / 10,
            chainsMs: Math.round(state.lastRoTiming.chainsMs * 10) / 10,
            colInMs: Math.round(state.lastRoTiming.colInMs * 10) / 10,
            colTfMs: state.lastRoTiming.colTfMs === null ? null : Math.round(state.lastRoTiming.colTfMs * 10) / 10,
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
    state.result = { backends: { ...snapshot.backends }, fallbackReasons: { ...snapshot.fallbackReasons }, stages: { ...snapshot.stages } };
    window.__KUZUSHIJI_DEMO_STATE__ = snapshot;
  }

  /**
   * Single-flight threshold update & reading-order execution (prevents concurrent ORT session.run()).
   */
  async function applyThresholdAndReadingOrder(thresh, signal = imagePageSignal(), operation = beginOperation(true)) {
    const page = state.cachedPage;
    if (!page || signal.aborted) return;
    state.roRunning = true;
    el.rerunBtn.disabled = true;
    try {
      const all = page.allCandidates;
      let count = 0;
      while (count < all.length && all[count].score >= thresh) count++;
      const activeBoxes = all.slice(0, count);
      let result = null;
      if (RO && (state.isRunning || state.readingOrderAvailable)) {
        try {
          const roiSlice = page.allRoiPooled.subarray(0, count * ROI_DIM);
          result = await executeReadingOrder(activeBoxes, roiSlice, page.newW, page.newH, signal, operation);
          checkAbort(signal);
        } catch (err) {
          if (signal.aborted) {
            if (!state.isRunning && !pageDisposed) {
              updateBackendReadout();
              el.hoverInfo.textContent = 'ページを離れたため読み順推定を中止しました。「再推論」で再実行できます';
            }
            return;
          }
          console.warn('[kuzushiji-demo] Reading-order failed; degrading to detection-only:', err);
          state.readingOrderAvailable = false;
          state.readingOrderError = errorMessage(err);
          maybeDestroyUnusedWebGpuDevice();
        }
      }
      if (result) {
        state.readingOrderAvailable = true;
        state.readingOrderError = '';
      }
      state.hasError = false;
      state.hoveredIndex = -1;
      state.currentDetections = result?.orderedDetections ?? activeBoxes;
      state.currentColumns = result?.columns ?? [];
      state.lastRoTiming = result?.breakdown ?? null;
      showInspectionHint();
      state.appliedThresh = thresh;
      updateMetricsAndTelemetry(thresh, operation);
      updateBackendReadout();
      renderCanvas();
    } catch (err) {
      if (signal.aborted) return;
      if (state.isRunning) throw err;
      restoreAppliedThreshold();
      reportError('閾値の適用に失敗しました', err);
    } finally {
      state.roRunning = false;
      if (!state.isRunning && !pageDisposed) {
        hideOverlay();
        el.rerunBtn.disabled = !state.currentImage;
        startPendingInput();
      }
    }
  }

  async function copyAndDisposeOutput(signal, outputs, key) {
    const tensor = outputs[key];
    const raw = await tensor.getData();
    checkAbort(signal);
    // WebGL から読み戻した配列は所有権ごと受け取り、複製しません。
    const data = tensor.ownsData ? raw : new Float32Array(raw);
    disposeTensor(tensor);
    delete outputs[key];
    return data;
  }

  async function runInferenceOnCurrentImage(signal = imagePageSignal()) {
    if (!state.currentImage || isImageBusy()) return;
    if (signal.aborted) return;
    state.isRunning = true;
    const operation = beginOperation(false);
    state.stage1Provider = 'wasm';
    state.retryDetectionOnInput = true;
    state.hasError = false;
    el.rerunBtn.disabled = true;
    // Release previous page's cached tensors before starting new inference
    state.cachedPage = null;

    let prep = null;
    try {
      const useIosWebGpu = Boolean(ENV.iosWebgpuDefault && !iosWebGpu.pinned);
      if (!useIosWebGpu) await prepareStage('det', signal, operation);
      checkAbort(signal);
      updateBackendReadout();
      const backendLabel = useIosWebGpu ? 'WebGPU (FP16 分割)'
        : state.backends.det === 'webgpu' ? 'WebGPU'
        : state.backends.det === 'webgl' ? 'WebGL' : 'WASM (CPU)';
      showOverlay(
        `文字検出・読み順推定を実行しています（${backendLabel}）`,
        state.backends.det === 'wasm'
          ? 'CPU 推論のため数秒〜二十数秒かかる場合があります'
          : 'GPU 上で推論を実行中...'
      );

      // Yield cleanly (using setTimeout rather than rAF so background tabs never stall)
      await new Promise((resolve) => setTimeout(resolve, 32));

      checkAbort(signal);
      const tPre0 = performance.now();
      prep = preprocessImage(state.currentImage);
      const preprocessMs = performance.now() - tPre0;
      state.inputPadShape = [prep.padH, prep.padW];

      let detRes;
      if (useIosWebGpu) {
        try {
          detRes = await runIosWebGpuDetection(prep, signal, operation);
        } catch (error) {
          if (signal?.aborted || pageDisposed || isAbortError(error)) {
            clearIosWebGpuInflight();
            throw error;
          }
          if (isDownloadError(error)) {
            await releaseIosWebGpuSessions();
            throw error;
          }
          console.warn('[kuzushiji-demo] iOS WebGPU failed, retrying the same image on WASM:', error);
          await releaseIosWebGpuSessions();
          state.sessions.det = await createOrtWasmSessionFor(
            'det', MODEL_LOAD.det.label, MODEL_LOAD.det.basePct, MODEL_LOAD.det.spanPct, signal,
            'iOS WebGPU エラーのため WASM で再試行します。'
          );
          state.backends.det = 'wasm';
          state.fallbackReasons.det = `iOS WebGPU 推論時エラー: ${errorMessage(error)}`;
          detRes = await runSessionWithFallback(
            'det', signal, operation, { images: prep.input },
            async (outputs, runMs) => {
              const tRead0 = performance.now();
              const [, , fh, fw] = outputs.hm_logits.dims;
              const hmData = await copyAndDisposeOutput(signal, outputs, 'hm_logits');
              const whData = await copyAndDisposeOutput(signal, outputs, 'wh');
              const offData = await copyAndDisposeOutput(signal, outputs, 'off');
              const featData = outputs.feat ? await copyAndDisposeOutput(signal, outputs, 'feat') : null;
              const detInferMs = runMs + performance.now() - tRead0;
              return { hmData, whData, offData, fh, fw, featData, featTensor: null, detInferMs };
            }
          );
        }
        if (!detRes) {
          state.sessions.det = await createOrtWasmSessionFor(
            'det', MODEL_LOAD.det.label, MODEL_LOAD.det.basePct, MODEL_LOAD.det.spanPct, signal,
            'この端末では iOS WebGPU を利用できないため WASM で実行します。'
          );
          state.backends.det = 'wasm';
          state.fallbackReasons.det = iosWebGpu.lockReason || '';
          detRes = await runSessionWithFallback(
            'det', signal, operation, { images: prep.input },
            async (outputs, runMs) => {
              const tRead0 = performance.now();
              const [, , fh, fw] = outputs.hm_logits.dims;
              const hmData = await copyAndDisposeOutput(signal, outputs, 'hm_logits');
              const whData = await copyAndDisposeOutput(signal, outputs, 'wh');
              const offData = await copyAndDisposeOutput(signal, outputs, 'off');
              const featData = outputs.feat ? await copyAndDisposeOutput(signal, outputs, 'feat') : null;
              const detInferMs = runMs + performance.now() - tRead0;
              return { hmData, whData, offData, fh, fw, featData, featTensor: null, detInferMs };
            }
          );
        }
      } else {
        detRes = await runSessionWithFallback(
          'det', signal,
          operation,
          { images: prep.input },
          async (outputs, runMs) => {
            const tRead0 = performance.now();
            const [, , fh, fw] = outputs.hm_logits.dims;
            const hmData = await copyAndDisposeOutput(signal, outputs, 'hm_logits');
            const whData = await copyAndDisposeOutput(signal, outputs, 'wh');
            const offData = await copyAndDisposeOutput(signal, outputs, 'off');
            let featData = null;
            let featTensor = null;
            if (outputs.feat && RO) {
              const isGpuFeat = outputs.feat.location === 'gpu-buffer';
              featData = await outputs.feat.getData();
              checkAbort(signal);
              if (isGpuFeat) {
                disposeTensor(outputs.feat);
                delete outputs.feat;
              } else {
                featTensor = outputs.feat;
                delete outputs.feat;
              }
            }
            const detInferMs = runMs + performance.now() - tRead0;
            return { hmData, whData, offData, fh, fw, featData, featTensor, detInferMs };
          },
          (res) => disposeTensor(res?.featTensor)
        );
      }
      state.stage1Provider = state.stage1Provider === 'ios-webgpu-fp16-split3'
        ? state.stage1Provider
        : state.backends.det === 'webgpu'
          ? 'webgpu'
          : state.backends.det === 'webgl' ? 'webgl' : 'wasm';
      prep.input = null;

      let allCandidates;
      let allRoiPooled = new Float32Array(0);
      let roiAllMs = 0;
      const detInferMs = detRes.detInferMs;
      try {
        checkAbort(signal);
        allCandidates = detRes.allCandidates || decodeCenterNetPeaks(
            detRes.hmData, detRes.whData, detRes.offData, detRes.fh, detRes.fw,
            prep.newW, prep.newH, prep.scale, MIN_SLIDER_THRESH, prep.origW, prep.origH
          );
        allRoiPooled = detRes.allRoiPooled || allRoiPooled;
        roiAllMs = detRes.roiAllMs || roiAllMs;
        if (detRes.featData && RO && allCandidates.length > 0) {
          showOverlay('文字特徴（RoIAlign）と読み順 GNN を実行しています', `候補 ${allCandidates.length} 字の特徴を抽出中...`);
          await new Promise((resolve) => setTimeout(resolve, 16));
          checkAbort(signal);
          assertPageActive();
          const tRoi0 = performance.now();
          allRoiPooled = RO.roiAlign(detRes.featData, 256, detRes.fh, detRes.fw, allCandidates, 3, 0.25);
          roiAllMs = performance.now() - tRoi0;
        }
      } finally {
        disposeTensor(detRes.featTensor);
        detRes.featTensor = null;
        detRes.featData = null;
      }

      checkAbort(signal);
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

      operation.stages.det = 'completed';
      state.retryDetectionOnInput = false;
      const thresh = state.desiredThresh;
      state.pendingRoThresh = null;
      await applyThresholdAndReadingOrder(thresh, signal, operation);
      checkAbort(signal);
      assertPageActive();
      hideOverlay();
    } catch (err) {
      if (pageDisposed) return;
      if (signal.aborted) {
        // BFCache への退避で WebGL 資源を解放したため中止しました。復帰後に再推論できます。
        updateBackendReadout();
        hideOverlay();
        el.hoverInfo.textContent = `ページを離れたため推論を中止しました。${state.result ? '前回の結果を表示しています。' : ''}「再推論」で再実行できます`;
        return;
      }
      console.error('[kuzushiji-demo] Inference failed:', err);
      restoreAppliedThreshold();
      reportError('推論エラー', err, '推論エラーが発生しました');
    } finally {
      state.isRunning = false;
      el.rerunBtn.disabled = pageDisposed || !state.currentImage;
      startPendingInput();
    }
  }

  /** @typedef {{superseded?: boolean, failed?: boolean, message?: string} | void} LoadResult */
  /** @typedef {() => Promise<LoadResult>} LoadTask */
  /** @type {{load: LoadTask, signal: AbortSignal, resolve: (value: LoadResult | Promise<LoadResult>) => void, cancel: () => void} | null} */
  let pendingExternalLoad = null;
  /** @type {AbortController | null} */
  let imageLoad = null;

  function takePendingExternalLoad() {
    const next = pendingExternalLoad;
    pendingExternalLoad = null;
    el.waitingInput.hidden = true;
    next?.signal?.removeEventListener('abort', next.cancel);
    return next;
  }

  function startPendingInput() {
    if (isImageBusy() || pageLifetime.signal.aborted) return;
    const next = takePendingExternalLoad();
    // 読込の開始だけでは旧画像が残る。希望値は次の検出または旧画像の再計算で消費する。
    if (next) {
      next.resolve(next.load());
      return;
    }
    const thresh = state.pendingRoThresh;
    state.pendingRoThresh = null;
    if (thresh !== null && (!state.result || thresh !== state.appliedThresh)) {
      if (state.cachedPage) void applyThresholdAndReadingOrder(thresh);
      else if (state.retryDetectionOnInput) void runInferenceOnCurrentImage();
    }
  }

  /** @param {LoadTask} load @param {AbortSignal} signal @param {string} title @returns {Promise<LoadResult>} */
  function queueImageLoad(load, signal, title) {
    imageLoad?.abort();
    takePendingExternalLoad()?.resolve({ superseded: true });
    el.waitingInput.textContent = `次の画像を待機中：${title}`;
    el.waitingInput.hidden = false;
    return new Promise((resolve) => {
      const cancel = () => takePendingExternalLoad()?.resolve({ superseded: true });
      pendingExternalLoad = { load, signal, resolve, cancel };
      signal?.addEventListener('abort', cancel, { once: true });
    });
  }

  function isImageBusy() {
    return !ingressReady || pageDisposed || Boolean(imageLoad) || state.isRunning || state.roRunning;
  }

  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  /** @typedef {{kind: string, sampleId?: string, title: string, source: string, mimeType: string}} ImageMeta */
  /** @param {string} src @param {ImageMeta} meta @param {AbortSignal | undefined} signal @param {AbortSignal} pageSignal */
  async function loadSourceImage(src, meta, signal, pageSignal = imagePageSignal()) {
    assertPageActive();
    imageLoad = new AbortController();
    el.cancelImage.hidden = false;
    el.rerunBtn.disabled = true;
    showOverlay('画像を読み込んでいます', meta.title);
    const parent = createScopedSignal(signal, pageSignal);
    const scoped = createScopedSignal(imageLoad.signal, parent.signal);
    let createdObjectUrl = null;
    try {
      const img = await loadImageFromUrl(src, scoped.signal);
      checkAbort(scoped.signal);
      const shouldDownscale = ENV.isMobile;
      const { img: finalImg, origW, origH, wasDownscaled, objectUrl } = shouldDownscale
        ? await downscaleImageIfNeeded(img, MAX_IMAGE_LONG_SIDE, scoped.signal, meta?.mimeType || '')
        : { img, origW: img.naturalWidth, origH: img.naturalHeight, wasDownscaled: false, objectUrl: null };
      createdObjectUrl = objectUrl || null;
      checkAbort(scoped.signal);
      assertPageActive();
      revokeObjectUrl();
      state.objectUrl = createdObjectUrl || (src.startsWith('blob:') ? src : null);
      createdObjectUrl = null;
      el.imageError.hidden = true;
      state.imageId++;
      state.selectedSampleId = meta.sampleId ?? null;
      updateSampleRadioUI();
      state.retryDetectionOnInput = false;
      state.appliedThresh = state.desiredThresh;
      state.readingOrderAvailable = Boolean(RO);
      state.readingOrderError = RO ? '' : 'reading_order.js が読み込まれていません';
      state.currentImage = finalImg;
      state.currentMeta = meta;
      state.hasError = false;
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
      resetResultMetrics();
      el.hoverInfo.textContent = '';
      renderCanvas();
      window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', {
        detail: { kind: meta.kind, sampleId: meta.sampleId, imageId: state.imageId },
      }));
      return true;
    } catch (err) {
      if (!scoped.signal.aborted) throw err;
      if (!state.currentImage && !pageDisposed) {
        el.currentImageTitle.textContent = '画像の読み込みを中止しました。サンプルか画像ファイルを選び直してください';
      }
      return false;
    } finally {
      if (createdObjectUrl) URL.revokeObjectURL(createdObjectUrl);
      if (src.startsWith('blob:') && state.objectUrl !== src) URL.revokeObjectURL(src);
      hideOverlay();
      scoped.cleanup();
      parent.cleanup();
      imageLoad = null;
      el.cancelImage.hidden = true;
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
      throw abortReason(signal);
    }

    const objectUrl = URL.createObjectURL(blob);
    try {
      const resizedImg = await loadImageFromUrl(objectUrl, signal);
      if (pageDisposed || signal?.aborted) {
        assertPageActive();
        throw abortReason(signal);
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
        reject(abortReason(signal));
        return;
      }
      const img = new Image();
      img.decoding = 'async';
      const timer = window.setTimeout(() => {
        cleanup();
        img.removeAttribute('src');
        reject(new Error('画像の読み込みがタイムアウトしました。再度お試しください。'));
      }, 45000);
      const cleanup = () => {
        clearTimeout(timer);
        img.onload = null;
        img.onerror = null;
        signal?.removeEventListener('abort', cancel);
      };
      const cancel = () => {
        cleanup();
        img.removeAttribute('src');
        reject(abortReason(signal));
      };
      signal?.addEventListener('abort', cancel, { once: true });
      img.onload = () => {
        cleanup();
        resolve(img);
      };
      img.onerror = () => {
        cleanup();
        reject(new Error('画像の読み込みに失敗しました。画像の形式や破損をご確認ください。'));
      };
      img.src = src;
    });
  }

  function imagePageSignal() {
    return pageLifetime.signal;
  }

  /** @param {string} name @param {string} reason */
  function showImageError(name, reason) {
    const retained = state.currentImage ? '前の画像を維持しています。' : '画像を選び直してください。';
    document.getElementById('imageErrorText').textContent = `${name}：${reason} ${retained}`;
    el.imageError.hidden = false;
    if (ingressReady && !isImageBusy() && !state.currentImage) hideOverlay();
  }

  function requestLocalImage() {
    el.imageError.hidden = true;
    window.dispatchEvent(new Event('kuzushiji:localrequest'));
  }

  /** @param {typeof SAMPLES[number]} sample @returns {Promise<LoadResult>} */
  async function selectSample(sample, notify = true, signal = imagePageSignal(), infer = true) {
    if (signal.aborted) return;
    if (notify) requestLocalImage();
    if (isImageBusy()) return queueImageLoad(() => selectSample(sample, false, signal, infer), signal, sample.title);
    try {
      const loaded = await loadSourceImage(sample.src, { kind: 'sample', sampleId: sample.id, title: sample.title, source: sample.meta, mimeType: 'image/jpeg' }, signal);
      if (!loaded || signal.aborted) return;
      if (infer) await runInferenceOnCurrentImage(signal);
      else {
        updateBackendReadout();
        el.hoverInfo.textContent = 'サンプルを選択するか「再推論」を押すと推論を開始します（初回推論時にモデルを読み込みます）';
      }
    } catch (err) {
      if (signal.aborted) return;
      showImageError(sample.title, errorMessage(err));
    } finally {
      startPendingInput();
    }
  }

  /** @param {File} file @param {Omit<ImageMeta, 'mimeType'> | null} customMeta
   * @param {AbortSignal} [signal] @returns {Promise<LoadResult>} */
  async function handleUserFile(file, customMeta = null, signal, notify = true, pageSignal = imagePageSignal()) {
    if (!file || pageSignal.aborted || signal?.aborted) return { superseded: true };
    if (!file.type.startsWith('image/')) {
      showImageError(file.name, '未対応のファイル形式です。JPEG・PNG・WebP などの画像ファイルを選択してください。');
      return;
    }
    const kind = customMeta?.kind || 'file';
    if (notify && kind === 'file') {
      requestLocalImage();
    }
    if (isImageBusy()) {
      return queueImageLoad(() => handleUserFile(file, customMeta, signal, false, pageSignal), signal || pageSignal, customMeta?.title || file.name);
    }
    try {
      const loaded = await loadSourceImage(URL.createObjectURL(file), {
        kind,
        title: customMeta?.title || file.name,
        source: customMeta?.source || `ローカル画像（${(file.size / 1024).toFixed(1)} KB）`,
        mimeType: file.type,
      }, signal, pageSignal);
      if (!loaded || pageSignal.aborted) return { superseded: true };
      await runInferenceOnCurrentImage(pageSignal);
    } catch (err) {
      if (pageSignal.aborted || signal?.aborted) return { superseded: true };
      if (kind === 'file') showImageError(file.name, errorMessage(err));
      return { failed: true, message: errorMessage(err) };
    } finally {
      startPendingInput();
    }
  }

  /** @param {Blob} blob @param {{kind?:string, title?:string, source?:string, fileName?:string, signal?:AbortSignal}} meta */
  function loadIngressBlob(blob, meta = {}) {
    const mime = blob.type.startsWith('image/') ? blob.type : 'image/jpeg';
    const ext = mime.includes('png') ? 'png' : mime.includes('webp') ? 'webp' : 'jpg';
    const file = new File([blob], meta.fileName || `iiif_page.${ext}`, { type: mime });
    return handleUserFile(file, {
      kind: meta.kind || 'iiif',
      title: meta.title || file.name,
      source: meta.source || 'IIIF / URL 画像',
    }, meta.signal);
  }

  function updateSampleRadioUI() {
    const buttons = el.sampleList.querySelectorAll('.sample-option');
    const target = el.sampleList.contains(document.activeElement) ? document.activeElement :
      Array.from(buttons).find((btn) => btn.dataset.sampleId === state.selectedSampleId) ?? buttons[0];
    buttons.forEach((btn) => {
      btn.tabIndex = btn === target ? 0 : -1;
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
    updateSampleRadioUI();
    el.sampleList.addEventListener('keydown', (event) => {
      const buttons = Array.from(el.sampleList.children);
      const index = buttons.indexOf(event.target);
      const last = buttons.length - 1;
      const next = (index + 1) % buttons.length;
      const prev = (index + last) % buttons.length;
      /** @type {Record<string, number>} */
      const keys = { ArrowLeft: prev, ArrowUp: prev, ArrowRight: next, ArrowDown: next, Home: 0, End: last };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      const target = buttons[keys[event.key]];
      target.focus();
      updateSampleRadioUI();
      target.click();
    });
  }

  function bindFileEvents() {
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
  }

  /** @param {number} value */
  function displayThreshold(value) {
    state.desiredThresh = value;
    el.threshSlider.value = String(value);
    el.threshValue.textContent = value.toFixed(2);
    const ratio = (value - MIN_SLIDER_THRESH) / (MAX_SLIDER_THRESH - MIN_SLIDER_THRESH);
    document.getElementById('sliderControl').style.setProperty('--slider-ratio', ratio.toFixed(4));
  }

  function restoreAppliedThreshold() {
    if (state.pendingRoThresh === null && state.result) displayThreshold(state.appliedThresh);
  }

  function requestThreshold() {
    const value = el.threshSlider.valueAsNumber;
    if (imagePageSignal().aborted || value === state.desiredThresh) return;
    displayThreshold(value);
    state.pendingRoThresh = value;
    startPendingInput();
  }

  function showInspectionHint() {
    el.hoverInfo.textContent = state.readingOrderAvailable
      ? 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します'
      : 'ボックスにカーソルを合わせるとスコアを表示します';
  }

  /** @param {number} index */
  function inspectBox(index) {
    if (index === state.hoveredIndex) return;
    state.hoveredIndex = index;
    const b = state.currentDetections[index];
    if (b) {
      const orderStr = b.order !== null ? `読み順 #${b.order}（第 ${b.col} 列・${b.posInCol}/${b.colSize} 字目）｜` : '';
      el.hoverInfo.textContent = `${orderStr}スコア ${b.score.toFixed(3)} ｜ 位置 (${Math.round(b.x)}, ${Math.round(b.y)}) サイズ ${Math.round(b.w)}×${Math.round(b.h)} px`;
    } else {
      showInspectionHint();
    }
    renderCanvas();
  }

  function bindEvents() {
    displayThreshold(DEFAULT_SCORE_THRESH);
    el.threshSlider.addEventListener('input', requestThreshold);
    el.threshSlider.addEventListener('change', requestThreshold);
    document.getElementById('dismissImageError').addEventListener('click', () => {
      el.imageError.hidden = true;
      el.dropzone.focus();
    });
    document.getElementById('reloadPage').addEventListener('click', () => location.reload());
    el.cancelImage.addEventListener('click', () => imageLoad?.abort());
    el.showPrevious.addEventListener('click', () => {
      hideOverlay();
      el.canvas.focus();
    });
    el.toggleBoxes.addEventListener('change', renderCanvas);
    el.toggleOrder.addEventListener('change', renderCanvas);
    el.togglePath.addEventListener('change', renderCanvas);
    el.toggleScores.addEventListener('change', renderCanvas);
    el.rerunBtn.addEventListener('click', () => runInferenceOnCurrentImage());
    el.webglRetryBtn.addEventListener('click', retryWebGlFromPin);
    el.webgpuRetryBtn.addEventListener('click', retryIosWebGpuFromPin);
    compactLandscapeQuery?.addEventListener?.('change', () => {
      if (!state.hasError && !state.isRunning && !state.roRunning && state.result) {
        updateBackendReadout();
      }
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
      inspectBox(hit);
    });

    el.canvas.addEventListener('mouseleave', () => inspectBox(-1));
    el.canvas.addEventListener('blur', () => inspectBox(-1));
    el.canvas.addEventListener('keydown', (event) => {
      const last = state.currentDetections.length - 1;
      if (last < 0) return;
      const next = Math.min(last, state.hoveredIndex + 1);
      const prev = Math.max(0, state.hoveredIndex - 1);
      /** @type {Record<string, number>} */
      const keys = { ArrowLeft: prev, ArrowUp: prev, ArrowRight: next, ArrowDown: next, Home: 0, End: last, Escape: -1 };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      inspectBox(keys[event.key]);
    });
  }

  window.addEventListener('pagehide', (event) => {
    clearIosWebGpuInflight();
    state.pendingRoThresh = null;
    restoreAppliedThreshold();
    pageLifetime.abort(new DOMException('ページを離れました', 'AbortError'));
    takePendingExternalLoad()?.resolve({ superseded: true });
    if (isMobile) {
      // 正常な離脱は異常終了と区別するため、自タブの WebGL 実行中印を解除します（他タブの固定・印は残します）。
      if (activeWebGlOp) {
        finishWebGlOp(activeWebGlOp);
      }
      // BFCache へ入る場合も含め、新規 GPU 操作を止めて WebGL 資源を解放します。
      teardownWebGl();
    }
    if (event.persisted) return;
    pageDisposed = true;
    revokeObjectUrl();
    revokeOrtMjsBlobUrl();
    state.cachedPage = null;
    state.modelBytes.charGnn = null;
    state.modelBytes.colTf = null;
    const releases = STAGES.map((key) => {
      const session = state.sessions[key];
      state.sessions[key] = null;
      return releaseSession(session);
    });
    releases.push(releaseIosWebGpuSessions());
    void Promise.all(releases).then(destroyWebGpuDevice);
  });
  window.addEventListener('pageshow', (event) => {
    const syncControls = () => {
      displayThreshold(state.desiredThresh);
      if (state.currentImage) renderCanvas();
    };
    syncControls();
    window.setTimeout(syncControls, 0);
    // BFCache からの復帰: WebGL は次の推論時に遅延再初期化します。
    if (event.persisted && !pageDisposed && pageLifetime.signal.aborted) {
      pageLifetime = new AbortController();
      if (ingressReady && !state.hasError) updateBackendReadout();
      if (!state.currentImage && !state.hasError) {
        state.selectedSampleId = null;
        updateSampleRadioUI();
        hideOverlay();
        el.currentImageTitle.textContent = '画像の読み込みを中止しました。サンプルか画像ファイルを選び直してください';
      }
    }
  });
  window.addEventListener('error', (event) => {
    if (event.message) reportError('実行時エラー', event.error || event.message);
  });
  window.addEventListener('unhandledrejection', (event) => {
    reportError('実行時エラー', event.reason);
  });

  // 起動時のロック待ちにも通常の入力と同じキューを使い、最後に届いた画像だけを処理します。
  bindFileEvents();
  buildSampleList();
  bindEvents();
  document.getElementById('specReading').textContent =
    `RoIAlign (3×3)・k-NN (k=${KNN_K}) グラフ構築・文字チェイン復号・列ビーム探索 (beam=${BEAM_WIDTH})`;
  showOverlay(el.overlayTitle.textContent, el.overlayDetail.textContent);
  const startupSignal = imagePageSignal();
  window.KuzushijiImageIngress = { isBusy: isImageBusy, loadBlob: loadIngressBlob, hasImage: () => Boolean(state.currentImage) };
  const ENV = await detectRuntimeEnv();
  if (pageDisposed) return;
  document.getElementById('specDetection').textContent =
    `長辺 ${ENV.detLongSide}px・${PAD_DIVISOR} の倍数パディング・上限 ${DET_MAX_OBJS} 字・NMS IoU ${DET_NMS_IOU}`;
  window.__KUZUSHIJI_RUNTIME_ENV__ = Object.freeze({ ...ENV });
  webGl.pinned = ENV.webGlPinnedWasm;
  webGl.pinId = ENV.webGlPinnedId;
  webGl.pinTs = ENV.webGlPinnedTs;
  webGl.pinNote = ENV.webGlDisabledReason;
  iosWebGpu.pinned = ENV.iosWebgpuPinnedWasm;
  iosWebGpu.pinReason = ENV.iosWebgpuPinReason || '';
  window.__KUZUSHIJI_RUNTIME_STATE__ = currentRuntime;
  ingressReady = true;
  if (pageLifetime.signal.aborted) return;
  updateBackendReadout();
  if (pendingExternalLoad) startPendingInput();
  else if (!startupSignal.aborted) selectSample(SAMPLES[0], false, startupSignal, !ENV.isMobile);
})();
