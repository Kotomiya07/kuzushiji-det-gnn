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
 * デスクトップは ONNX Runtime Web の WebGPU を優先し、失敗時は WASM（CPU）へ退避します。
 * モバイル環境（iOS / iPadOS / Android）では WebGPU を一切試みず、初回推論時にだけ TensorFlow.js 4.22.0 の
 * WebGL 2 バックエンドで 3 モデルを実行します。WebGL を使えない・失敗した段は ONNX Runtime Web の WASM へ退避します。
 * WebGL の危険操作は WebGPU とは別名前空間の永続クラッシュ検知記録（localStorage）で保護します。
 * Graceful degradation: if reading-order sessions fail, detection-only boxes remain fully functional.
 */
(async () => {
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
  const MIN_MOBILE_GPU_BUFFER_BYTES = 128 * 1024 * 1024;
  const MAX_GPU_BUFFER_BYTES = 512 * 1024 * 1024;
  const WEBGPU_GUARD_KEY = 'kuzushiji_webgpu_guard_v1';
  const WEBGPU_INFLIGHT_PREFIX = 'kuzushiji_webgpu_inflight_';
  const WEBGPU_DONE_PREFIX = 'kuzushiji_webgpu_done_';
  const LEGACY_GUARD_KEY = 'kuzushiji_ios_webgpu_guard';
  const TAB_ID_KEY = 'kuzushiji_tab_id_v1';
  const GUARD_STALE_MS = 15_000;
  const PINNED_STATUS = 'WASM 固定（前回 GPU 停止・「閾値・表示・状態」で再試行可）';
  const PINNED_NOTE = 'WASM 固定: 前回の WebGPU 操作中にタブが異常終了したと判断しました。「WebGPU を再試行」から解除できます。';
  const STORAGE_BLOCKED_REASON = '端末ストレージへクラッシュ検知記録を保存できないため、WASM（CPU）で実行します';
  const OTHER_TAB_REASON = '別タブで WebGPU を実行中のため、このタブでは一時的に WASM で実行します';
  const MOBILE_WEBGPU_DISABLED_REASON = 'モバイル環境では安定性のため WebGPU を使用しません（WebGL 2 または WASM で実行します）';
  const ENABLE_MOBILE_WEBGPU = false;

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
  const WEBGL_STORAGE_BLOCKED_REASON = '端末ストレージへクラッシュ検知記録を保存・確認できないため、WebGL を使わず WASM（CPU）で実行します';
  const WEBGL_OTHER_TAB_REASON = '別タブで WebGL を実行中のため、このタブでは一時的に WASM で実行します';
  const WEBGL_CONTEXT_LOST_REASON = 'WebGL コンテキストを喪失したため、以後は WASM（CPU）で実行します';
  const URL_FORCED_WASM_REASON = 'URL の指定により WASM（CPU）で実行します';
  const MOBILE_WEBGL_NOTE = 'モバイル環境では WebGPU を使用せず、WebGL 2（TensorFlow.js）で実行します。WebGL を利用できない場合は WASM（CPU）へ自動で切り替えます。';
  /** @typedef {'det' | 'charGnn' | 'colTf'} Stage */
  /** @typedef {'localStorage' | 'sessionStorage'} GuardStorageName */
  /** @typedef {{status: 'inflight' | 'ok' | 'pinned_wasm' | 'cleared', stage?: Stage | 'probe' | 'backend', tabId?: string, opId?: string, pinId?: string, ts?: number, prevOk?: boolean, reason?: string}} GuardRecord */
  /** @typedef {{type: 'float32' | 'int32', data: Float32Array | Int32Array, dims: number[]}} CpuInput */
  /** @typedef {{opId: string, stage: Stage | 'probe' | 'backend'}} WebGlGuardOp */
  const STAGE_LABELS = { det: '検出', charGnn: '文字 GNN', colTf: '列 TF' };
  /** @type {Stage[]} */
  const STAGES = ['det', 'charGnn', 'colTf'];
  /** @type {GuardStorageName[]} */
  const GUARD_STORAGE_ORDER = ['localStorage', 'sessionStorage'];
  const compactLandscapeQuery = typeof window.matchMedia === 'function' ? window.matchMedia('(max-height: 540px)') : null;
  let THIS_TAB_ID = '';
  /** @type {{opId: string, storageName: GuardStorageName, stage: Stage | 'probe', prevOk: boolean, ts: number} | null} */
  let activeGuardOp = null;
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
    suspended: false,
    failureReason: '',
    stageBlocked: { det: '', charGnn: '', colTf: '' },
    pinned: false,
    pinId: '',
    pinTs: 0,
    pinNote: '',
    lifetime: new AbortController(),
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

  function makeUniqueId() {
    return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  }

  async function detectRuntimeEnv() {
    const params = new URLSearchParams(window.location.search);
    const forceWasmParam = params.get('webgpu') === '0' || params.get('wasm') === '1' ||
      (isMobile && params.get('webgl') === '0');
    let webGpuStorageBlocked = false;
    let webGpuPinnedWasm = false;
    let webGpuPinnedId = '';
    let webGpuPinnedTs = 0;
    let webGpuDisabledReason = forceWasmParam
      ? URL_FORCED_WASM_REASON
      : (isMobile && !ENABLE_MOBILE_WEBGPU ? MOBILE_WEBGPU_DISABLED_REASON : '');
    if (isMobile && ENABLE_MOBILE_WEBGPU) {
      const localWritable = Boolean(testGuardStorageWritable('localStorage'));
      const sessionWritable = Boolean(testGuardStorageWritable('sessionStorage'));
      webGpuStorageBlocked = !localWritable && !sessionWritable;
      let clonedParentWasInflight = false;
      if (!forceWasmParam && !webGpuStorageBlocked) {
        const tabInfo = initTabId();
        THIS_TAB_ID = tabInfo.tabId;
        if (tabInfo.clonedFromTabId) {
          // window.open() clones the still-alive parent tab's sessionStorage into this new tab.
          // Discard cloned sessionStorage inflight copies (never touching localStorage or pinned_wasm)
          // so a parent's private copy cannot later falsely pin this child tab.
          clonedParentWasInflight = discardClonedSessionInflight();
        }
      }
      const effective = resolveEffectiveGuardRecord();
      const record = effective?.record || null;
      webGpuPinnedWasm = record?.status === 'pinned_wasm';
      if (webGpuPinnedWasm) {
        webGpuPinnedId = record.pinId || '';
        webGpuPinnedTs = record.ts || 0;
        if (!forceWasmParam && effective.source === 'sessionStorage' && localWritable) {
          if (writeKeyToStorage('localStorage', WEBGPU_GUARD_KEY, record)) {
            removeStorageKey('sessionStorage', WEBGPU_GUARD_KEY);
          }
        }
      } else if (!forceWasmParam && !webGpuStorageBlocked) {
        const legacyCrash = readLegacyGuard();
        const activeInflights = collectActiveInflightEntries();
        const crashedEntry = activeInflights.find((e) =>
          !e.record.tabId || e.record.tabId === THIS_TAB_ID || Date.now() - (e.record.ts || 0) >= GUARD_STALE_MS
        );
        if (legacyCrash || crashedEntry) {
          webGpuPinnedWasm = true;
          const pinnedRecord = {
            status: 'pinned_wasm',
            pinId: makeUniqueId(),
            stage: crashedEntry?.record?.stage || 'det',
            ts: Date.now(),
          };
          webGpuPinnedId = pinnedRecord.pinId;
          webGpuPinnedTs = pinnedRecord.ts;
          const saved = writeKeyWithFallback(WEBGPU_GUARD_KEY, pinnedRecord);
          if (saved.ok && legacyCrash) removeStorageKey('sessionStorage', LEGACY_GUARD_KEY);
          if (saved.ok) {
            for (const item of activeInflights) {
              if (item === crashedEntry || !item.record.tabId || item.record.tabId === THIS_TAB_ID ||
                Date.now() - (item.record.ts || 0) >= GUARD_STALE_MS) {
                if (item.key !== WEBGPU_GUARD_KEY || item.source !== saved.storageName) {
                  removeStorageKey(item.source, item.key);
                }
              }
            }
          }
        } else if (activeInflights.length > 0 || clonedParentWasInflight) {
          webGpuDisabledReason = OTHER_TAB_REASON;
        }
        if (localWritable && sessionWritable) pruneOrphanedDoneRecords();
      }
      if (webGpuPinnedWasm) webGpuDisabledReason = PINNED_NOTE;
      else if (webGpuStorageBlocked && !forceWasmParam) webGpuDisabledReason = STORAGE_BLOCKED_REASON;
    }
    const allowWebGpu = !(isMobile && !ENABLE_MOBILE_WEBGPU) && !webGpuDisabledReason;
    const webGlGuard = isMobile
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
      detLongSide: isMobile ? 1280 : LONG_SIDE,
      maxMobilePixels: MAX_MOBILE_PIXELS,
      allowWebGpu,
      forceWasmParam,
      webGpuPinnedWasm,
      webGpuPinnedId,
      webGpuPinnedTs,
      webGpuStorageBlocked,
      webGpuDisabledReason,
      allowWebGl: isMobile && !webGlGuard.reason,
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
      if (pin.saved) {
        for (const item of crashed) {
          removeStorageKey('localStorage', item.key);
          removeStorageKey('localStorage', `${WEBGL_DONE_PREFIX}${item.record.opId}`);
        }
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
    const doneIds = new Set(done.entries.map((e) => e.record.opId));
    return {
      ok: inflight.ok && done.ok,
      entries: inflight.entries.filter((e) => e.record.status === 'inflight' && !doneIds.has(e.record.opId)),
    };
  }

  function pruneWebGlDoneRecords() {
    for (const item of listStorageEntriesByPrefix('localStorage', WEBGL_DONE_PREFIX).entries) {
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
    const latest = pins.entries.filter(({ record }) => record.status === 'pinned_wasm')
      .sort((a, b) => b.record.ts - a.record.ts)[0];
    if (latest || !pins.ok) return { ok: pins.ok, record: latest?.record || null };
    const legacy = readKeyDetailed('localStorage', WEBGL_GUARD_KEY);
    const record = parseGuardRaw(legacy.value);
    if (record?.status !== 'pinned_wasm') return { ok: legacy.ok, record: null };
    // 旧候補版の共通キーは削除せず、表示した世代だけを解除済みとして扱います。
    const cleared = readKeyDetailed('localStorage', `${WEBGL_GUARD_KEY}_cleared`);
    return { ok: cleared.ok, record: cleared.value === legacy.value ? null : record, legacy: true };
  }

  function retryWebGlFromPin() {
    const current = readWebGlPin();
    const record = current.record;
    const matches = record && (record.pinId || webGl.pinId ? record.pinId === webGl.pinId : record.ts === webGl.pinTs);
    if (!current.ok || !(matches && current.legacy
      ? writeLocalVerified(`${WEBGL_GUARD_KEY}_cleared`, record)
      : removeLocalVerified(`${WEBGL_PIN_PREFIX}${webGl.pinId}`))) {
      el.backendNote.textContent = '固定の解除をストレージで確認できませんでした。WASM 固定を維持します。';
      return;
    }
    const url = new URL(window.location.href);
    if (url.searchParams.get('webgl') === '0') url.searchParams.delete('webgl');
    if (url.searchParams.get('webgpu') === '0') url.searchParams.delete('webgpu');
    if (url.searchParams.get('wasm') === '1') url.searchParams.delete('wasm');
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
    writeKeyToStorage('localStorage', `${WEBGL_DONE_PREFIX}${op.opId}`, { status: 'cleared', opId: op.opId, ts: Date.now() });
    return false;
  }

  /** @param {WebGlGuardOp} op */
  function finishWebGlOp(op) {
    activeWebGlOp = null;
    if (disarmWebGlOp(op)) return true;
    const saved = persistWebGlPin(op.stage, 'disarm_failed');
    Object.assign(webGl, { pinned: true, pinId: saved.pinId, pinTs: saved.ts, pinNote: webGlPinNote('disarm_failed') });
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
          throw refuse(WEBGL_STORAGE_BLOCKED_REASON);
        }
      }
      return result;
    }
  }

  /** @param {GuardStorageName} name */
  function testGuardStorageWritable(name) {
    try {
      const storage = window[name];
      const key = `${WEBGPU_GUARD_KEY}_test`;
      storage.setItem(key, '1');
      storage.removeItem(key);
      return storage;
    } catch {
      return null;
    }
  }

  function initTabId(storageKey = TAB_ID_KEY, stateKey = 'kuzushijiTabId') {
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

  function discardClonedSessionInflight() {
    let found = false;
    const main = readStorageGuardDetailed('sessionStorage');
    if (main.ok && main.record?.status === 'inflight') {
      found = true;
      removeStorageKey('sessionStorage', WEBGPU_GUARD_KEY);
    }
    const perOp = listStorageEntriesByPrefix('sessionStorage', WEBGPU_INFLIGHT_PREFIX);
    for (const item of perOp.entries) {
      if (item.record?.status === 'inflight') {
        found = true;
        removeStorageKey('sessionStorage', item.key);
      }
    }
    if (readLegacyGuard()) {
      found = true;
      removeStorageKey('sessionStorage', LEGACY_GUARD_KEY);
    }
    return found;
  }

  function readLegacyGuard() {
    try {
      return window.sessionStorage.getItem(LEGACY_GUARD_KEY) === 'inflight';
    } catch {
      return false;
    }
  }

  /**
   * @param {string | null} raw
   * @returns {GuardRecord | null}
   */
  function parseGuardRaw(raw) {
    if (!raw) return null;
    try {
      const record = raw.startsWith('{') ? JSON.parse(raw) : { status: raw };
      if (['inflight', 'ok', 'pinned_wasm', 'cleared'].includes(record?.status)) return record;
    } catch {
      return null;
    }
    return null;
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

  /**
   * @param {GuardStorageName} name
   * @returns {{ok: boolean, record: GuardRecord | null}}
   */
  function readStorageGuardDetailed(name) {
    const res = readKeyDetailed(name, WEBGPU_GUARD_KEY);
    if (!res.ok) return { ok: false, record: null };
    return { ok: true, record: parseGuardRaw(res.value) };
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
        if (!res.value) continue;
        const record = parseGuardRaw(res.value);
        if (record) entries.push({ key, source: name, record });
      }
      return { ok: true, entries };
    } catch {
      return { ok: false, entries };
    }
  }

  function collectDisarmedOpIds() {
    const ids = new Set();
    for (const name of GUARD_STORAGE_ORDER) {
      const main = readStorageGuardDetailed(name);
      if (main.ok && (main.record?.status === 'cleared' || main.record?.status === 'ok') && main.record.opId) {
        ids.add(main.record.opId);
      }
      const doneList = listStorageEntriesByPrefix(name, WEBGPU_DONE_PREFIX);
      for (const item of doneList.entries) {
        if ((item.record.status === 'cleared' || item.record.status === 'ok') && item.record.opId) {
          ids.add(item.record.opId);
        }
      }
    }
    return ids;
  }

  function collectAllRawInflightEntries() {
    const entries = [];
    const seen = new Set();
    for (const name of GUARD_STORAGE_ORDER) {
      const perOp = listStorageEntriesByPrefix(name, WEBGPU_INFLIGHT_PREFIX);
      for (const item of perOp.entries) {
        if (item.record.status === 'inflight') {
          const dedupeKey = `${name}:${item.record.opId || item.key}`;
          seen.add(dedupeKey);
          entries.push(item);
        }
      }
      const main = readStorageGuardDetailed(name);
      if (main.ok && main.record?.status === 'inflight') {
        const dedupeKey = `${name}:${main.record.opId || WEBGPU_GUARD_KEY}`;
        if (!seen.has(dedupeKey)) {
          entries.push({ key: WEBGPU_GUARD_KEY, source: name, record: main.record });
        }
      }
    }
    return entries;
  }

  function collectActiveInflightEntries() {
    const disarmed = collectDisarmedOpIds();
    return collectAllRawInflightEntries().filter((item) => !item.record.opId || !disarmed.has(item.record.opId));
  }

  function pruneOrphanedDoneRecords() {
    const rawInflights = collectAllRawInflightEntries();
    const rawOpIds = new Set(rawInflights.map((e) => e.record.opId).filter(Boolean));
    for (const name of GUARD_STORAGE_ORDER) {
      const doneList = listStorageEntriesByPrefix(name, WEBGPU_DONE_PREFIX);
      if (!doneList.ok) continue;
      for (const item of doneList.entries) {
        if (!item.record.opId || !rawOpIds.has(item.record.opId)) {
          removeStorageKey(name, item.key);
        }
      }
    }
  }

  /** @returns {{record: GuardRecord, source: GuardStorageName} | null} */
  function resolveEffectiveGuardRecord() {
    const localMain = readStorageGuardDetailed('localStorage').record;
    const sessionMain = readStorageGuardDetailed('sessionStorage').record;
    if (localMain?.status === 'pinned_wasm') return { record: localMain, source: 'localStorage' };
    if (sessionMain?.status === 'pinned_wasm') return { record: sessionMain, source: 'sessionStorage' };

    const activeInflights = collectActiveInflightEntries();
    if (activeInflights.length > 0) {
      const preferred = activeInflights.find((e) => e.source === 'localStorage') || activeInflights[0];
      return { record: preferred.record, source: preferred.source };
    }

    if (localMain?.status === 'ok' && sessionMain?.status === 'ok') {
      return (sessionMain.ts || 0) > (localMain.ts || 0)
        ? { record: sessionMain, source: 'sessionStorage' }
        : { record: localMain, source: 'localStorage' };
    }
    if (localMain?.status === 'ok') return { record: localMain, source: 'localStorage' };
    if (sessionMain?.status === 'ok') return { record: sessionMain, source: 'sessionStorage' };
    return null;
  }

  /** @returns {GuardRecord | null} */
  function readWebGpuGuard() {
    return resolveEffectiveGuardRecord()?.record ?? null;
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

  /**
   * @param {string} key
   * @param {GuardRecord} record
   * @param {GuardStorageName[]} order
   * @returns {{ok: boolean, storageName: GuardStorageName | null}}
   */
  function writeKeyWithFallback(key, record, order = GUARD_STORAGE_ORDER) {
    for (const name of order) {
      if (writeKeyToStorage(name, key, record)) return { ok: true, storageName: name };
    }
    return { ok: false, storageName: null };
  }

  /** @param {GuardStorageName} name */
  function removeStorageKey(name, key) {
    try {
      window[name].removeItem(key);
      return true;
    } catch {
      return false;
    }
  }

  /** @param {GuardRecord | null} rec */
  function matchesObservedPin(rec) {
    if (rec?.status !== 'pinned_wasm') return false;
    if (ENV.webGpuPinnedId || rec.pinId) return rec.pinId === ENV.webGpuPinnedId;
    return (rec.ts || 0) === ENV.webGpuPinnedTs;
  }

  function retryWebGpuFromPin() {
    // Only remove the exact pinned_wasm generation shown by this page.
    // Never delete another tab's active inflight record or a newer pinned_wasm generation!
    for (const name of GUARD_STORAGE_ORDER) {
      const cur = readStorageGuardDetailed(name);
      if (cur.ok && matchesObservedPin(cur.record)) {
        removeStorageKey(name, WEBGPU_GUARD_KEY);
      }
    }
    const url = new URL(window.location.href);
    if (url.searchParams.get('webgpu') === '0') url.searchParams.delete('webgpu');
    if (url.searchParams.get('wasm') === '1') url.searchParams.delete('wasm');
    if (url.href !== window.location.href) window.location.replace(url.href);
    else window.location.reload();
  }

  /**
   * Disarms ONLY the specific in-flight operation owned by this document (`op.opId`).
   * Preserves any other tab's concurrent inflight record and persists a per-op completion proof
   * (`WEBGPU_DONE_PREFIX + opId`) whenever reading or removing the primary storage fails.
   * @param {{opId: string, storageName: GuardStorageName, stage: Stage | 'probe', prevOk: boolean, ts: number} | null} op
   */
  function disarmActiveGuardOp(op) {
    if (!op) return true;
    const perOpKey = `${WEBGPU_INFLIGHT_PREFIX}${op.opId}`;
    const doneKey = `${WEBGPU_DONE_PREFIX}${op.opId}`;
    const doneRecord = { status: op.prevOk ? 'ok' : 'cleared', opId: op.opId, ts: Date.now() };
    const otherName = op.storageName === 'localStorage' ? 'sessionStorage' : 'localStorage';
    let clean = true;

    const perOpReadBefore = readKeyDetailed(op.storageName, perOpKey);
    if (!perOpReadBefore.ok) {
      clean = false;
    } else if (perOpReadBefore.value !== null) {
      const removed = removeStorageKey(op.storageName, perOpKey);
      const after = readKeyDetailed(op.storageName, perOpKey);
      if (!removed || !after.ok || after.value !== null) clean = false;
    }

    const mirrorRead = readStorageGuardDetailed(op.storageName);
    if (!mirrorRead.ok) {
      // M-3: Cannot read WEBGPU_GUARD_KEY to confirm ownership; do NOT delete it blindly, treat as disarm failure!
      clean = false;
    } else if (mirrorRead.record?.status === 'inflight' && mirrorRead.record.opId === op.opId) {
      const remainingOther = collectActiveInflightEntries().find((e) => e.record.opId !== op.opId);
      if (remainingOther) {
        if (!writeKeyToStorage(op.storageName, WEBGPU_GUARD_KEY, remainingOther.record)) clean = false;
      } else if (op.prevOk) {
        if (!writeKeyToStorage(op.storageName, WEBGPU_GUARD_KEY, doneRecord)) clean = false;
      } else {
        const removedMirror = removeStorageKey(op.storageName, WEBGPU_GUARD_KEY);
        const afterMirror = readKeyDetailed(op.storageName, WEBGPU_GUARD_KEY);
        if (!removedMirror || !afterMirror.ok || afterMirror.value !== null) {
          clean = false;
          // Best-effort overwrite so WEBGPU_GUARD_KEY no longer shows inflight if setItem still works
          writeKeyToStorage(op.storageName, WEBGPU_GUARD_KEY, doneRecord);
        }
      }
    }

    if (!clean) {
      // Persist an isolated per-op completion proof that future ops will NEVER overwrite (M-2 & M-3).
      writeKeyWithFallback(doneKey, doneRecord, [op.storageName, otherName]);
    }
    return clean;
  }

  /**
   * @template T
   * @param {Stage | 'probe'} stage
   * @param {() => Promise<T>} operation
   * @param {((result: T) => void | Promise<void>) | null} onDisarmFailure
   * @returns {Promise<T>}
   */
  async function withWebGpuGuard(stage, operation, onDisarmFailure = null) {
    if (!ENV.isMobile) return operation();
    const current = readWebGpuGuard();
    if (current?.status === 'pinned_wasm' || current?.status === 'inflight') {
      webGpuFailureReason = current.status === 'pinned_wasm' ? PINNED_NOTE : OTHER_TAB_REASON;
      throw new Error(webGpuFailureReason);
    }
    const ts = Date.now();
    const opId = makeUniqueId();
    const prevOk = current?.status === 'ok';
    const record = {
      status: 'inflight',
      stage,
      tabId: THIS_TAB_ID,
      opId,
      ts,
      prevOk,
    };
    const perOpKey = `${WEBGPU_INFLIGHT_PREFIX}${opId}`;
    const writeRes = writeKeyWithFallback(perOpKey, record);
    if (!writeRes.ok || !writeRes.storageName) {
      webGpuFailureReason = STORAGE_BLOCKED_REASON;
      throw new Error(webGpuFailureReason);
    }
    const op = { opId, storageName: writeRes.storageName, stage, prevOk, ts };
    // Check for a concurrent tab that wrote its own inflight key in the race window (B-1).
    const concurrent = collectActiveInflightEntries().filter((e) => e.record.opId !== opId);
    const lostRace = concurrent.some((e) => {
      const otherTs = e.record.ts || 0;
      if (otherTs !== ts) return otherTs < ts;
      return (e.record.opId || '') < opId;
    });
    if (lostRace) {
      disarmActiveGuardOp(op);
      webGpuFailureReason = OTHER_TAB_REASON;
      throw new Error(webGpuFailureReason);
    }
    // Mirror into WEBGPU_GUARD_KEY only if it does not already hold pinned_wasm or another op's inflight.
    const mirrorCur = readStorageGuardDetailed(writeRes.storageName);
    if (mirrorCur.ok && mirrorCur.record?.status !== 'pinned_wasm' &&
      !(mirrorCur.record?.status === 'inflight' && mirrorCur.record.opId && mirrorCur.record.opId !== opId)) {
      writeKeyToStorage(writeRes.storageName, WEBGPU_GUARD_KEY, record);
    }
    activeGuardOp = op;
    let succeeded = false;
    let result;
    let disarmed = true;
    try {
      result = await operation();
      succeeded = true;
    } finally {
      if (activeGuardOp === op) activeGuardOp = null;
      disarmed = disarmActiveGuardOp(op);
      if (!disarmed && !webGpuFailureReason) {
        webGpuFailureReason = STORAGE_BLOCKED_REASON;
      }
    }
    if (succeeded && !disarmed) {
      await onDisarmFailure?.(result);
      throw new Error(STORAGE_BLOCKED_REASON);
    }
    return result;
  }

  function markWebGpuPageSucceeded() {
    if (!ENV.isMobile || !ENV.allowWebGpu || webGpuFailureReason) return;
    const current = readWebGpuGuard();
    if (!current) writeKeyWithFallback(WEBGPU_GUARD_KEY, { status: 'ok', ts: Date.now() });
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
    webgpuRetryBtn: document.getElementById('webgpuRetryBtn'),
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
    pendingRoThresh: null,
    appliedThresh: DEFAULT_SCORE_THRESH,
    retryDetectionOnInput: false,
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
    if (mode === 'webgpu' || mode === 'webgl') el.statusDot.classList.add('is-gpu');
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

  function resetResultMetrics() {
    el.metricCount.textContent = '-';
    el.metricInferMs.textContent = '-';
    el.metricInferMs.title = '';
    el.metricTensor.textContent = '-';
    el.metricBackend.textContent = ENV.webGpuPinnedWasm || webGl.pinned ? 'WASM (固定)' : '-';
    el.metricBackend.title = '';
    el.timingBreakdown.textContent = '';
    window.__KUZUSHIJI_DEMO_STATE__ = null;
  }

  function reportError(title, error, overlayTitle = null) {
    const message = errorMessage(error);
    state.hasError = true;
    if (!state.cachedPage) resetResultMetrics();
    setStatus('error', title);
    el.backendNote.className = 'backend-note is-error';
    el.backendNote.textContent = `${title}: ${message}`;
    if (overlayTitle) showOverlay(overlayTitle, message);
  }

  function mobileBackendNote() {
    return `モバイル: 入力長辺 ${ENV.detLongSide}px、余白を加える前の面積は ${ENV.maxMobilePixels.toLocaleString('ja-JP')} 画素まで。WASM 実行時は ${ENV.wasmNumThreads} スレッド。`;
  }

  function canStillUseWebGl() {
    return ENV.allowWebGl && !webGl.pinned && !webGl.failureReason;
  }

  function updateBackendReadout() {
    const { det, charGnn, colTf } = state.backends;
    const detectionOnly = Boolean(det && !state.readingOrderAvailable);
    const timing = state.cachedPage && state.lastRoTiming;
    const stages = detectionOnly ? ['det'] : STAGES.filter((key) => !timing || key === 'det' ||
      (key === 'charGnn' ? timing.charGnnMs : timing.colTfMs) !== null);
    const providers = stages.map((key) => state.backends[key]);
    const hasWebGpu = providers.includes('webgpu');
    const hasWebGl = providers.includes('webgl');
    const hasGpu = hasWebGpu || hasWebGl;
    const gpuName = hasWebGl ? 'WebGL' : 'WebGPU';
    const hasWasm = providers.includes('wasm');
    const allReady = stages.length === STAGES.length && providers.every(Boolean);
    const pinned = ENV.webGpuPinnedWasm || webGl.pinned;
    const pinnedNote = webGl.pinned ? webGl.pinNote : PINNED_NOTE;
    const gpuDefault = ENV.allowWebGpu ? 'WebGPU 既定' : (canStillUseWebGl() ? 'WebGL 既定' : '');
    const isCompactLandscape = Boolean(compactLandscapeQuery?.matches);
    const stageSummary = STAGES.map((k) => `${STAGE_LABELS[k]}: ${stages.includes(k) ? state.backends[k] || '未読込' : '未実行'}`).join(' / ');
    const reasons = new Map();
    for (const key of STAGES) {
      const reason = state.fallbackReasons[key];
      if (!reason || (pinned && reason === pinnedNote)) continue;
      if (!reasons.has(reason)) reasons.set(reason, []);
      reasons.get(reason).push(STAGE_LABELS[key]);
    }
    const notes = [];
    if (pinned) notes.push(pinnedNote);
    el.webgpuRetryBtn.hidden = !ENV.webGpuPinnedWasm;
    el.webglRetryBtn.hidden = !webGl.pinned;
    if (hasGpu) {
      el.metricBackend.textContent = !hasWasm ? gpuName : hasWebGl
        ? (isCompactLandscape ? 'WGL/CPU' : 'WebGL + WASM')
        : (isCompactLandscape ? 'GPU/CPU' : 'GPU + WASM');
    } else {
      el.metricBackend.textContent = pinned ? 'WASM (固定)' : (hasWasm || !gpuDefault ? 'WASM (CPU)' : '-');
    }
    el.metricBackend.title = stageSummary;
    if (pinned && !hasGpu) {
      setStatus('wasm', webGl.pinned && pinnedNote !== WEBGL_PINNED_NOTE ? 'WASM 固定（終了記録を確認できません）' : PINNED_STATUS);
    } else if (!det) {
      const mode = gpuDefault || (ENV.forceWasmParam ? 'WASM 指定' : 'WASM 既定');
      setStatus(gpuDefault ? 'loading' : 'wasm', `待機中（${mode}・推論時にモデル読込）`);
      if (!ENV.isMobile) {
        if (ENV.webGpuDisabledReason) notes.push(`${ENV.webGpuDisabledReason}。`);
      } else if (gpuDefault) {
        notes.push(MOBILE_WEBGL_NOTE);
      } else if (!pinned) {
        notes.push(`${webGl.failureReason || ENV.webGlDisabledReason}。`);
      }
    } else if (detectionOnly) {
      setStatus(det, `${hasGpu ? gpuName : 'WASM'}（検出のみ）`);
    } else if (timing && stages.length < STAGES.length) {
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
    const warning = pinned || detectionOnly || reasons.size || !gpuDefault;
    el.backendNote.className = warning ? 'backend-note is-warning' : 'backend-note';
    el.backendNote.textContent = notes.join(' ');
  }

  /**
   * Stream-fetch a binary model with weighted overall progress reporting.
   */
  async function fetchModelWithProgress(url, label, basePct, spanPct, signal) {
    checkAbort(signal);
    const resp = await fetch(url, { signal });
    checkAbort(signal);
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
        checkAbort(signal);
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
  let ortMjsBlobUrl = null;
  let ortScriptInjectedByApp = false;
  let ortWebGpuAssetsReady = false;
  let webGpuProbePromise = null;
  let webGpuDevice = null;
  let webGpuFailureReason = '';
  let pageDisposed = false;
  const pageAbortController = new AbortController();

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
    return STAGES.some((key) => state.sessions[key] && state.backends[key] === 'webgpu');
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
    try {
      if (window.ort?.env?.wasm?.wasmBinary) {
        window.ort.env.wasm.wasmBinary = undefined;
      }
    } catch {
      // Ignore read-only mock env objects
    }
  }

  function ensureOrtLoaded(bundle) {
    if (!ortPromise) {
      ortPromise = (async () => {
        const hadExternalOrt = !ortScriptInjectedByApp && typeof window.ort !== 'undefined';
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
            ortScriptInjectedByApp = true;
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
        runtime.env.wasm.numThreads = ENV.wasmNumThreads;
        runtime.env.wasm.simd = true;
        runtime.env.wasm.proxy = false;
        if (!hadExternalOrt && bundle === 'ort.webgpu.min.js') {
          if (!ortWebGpuAssetsReady) {
            // Pre-fetch ORT's internal .mjs/.wasm BEFORE any GPU inflight guard is armed,
            // tracking asset readiness separately from script load so retries after HTTP errors
            // still fetch outside the GPU guard (M-1).
            const mjsUrl = `${ORT_WASM_CDN}ort-wasm-simd-threaded.asyncify.mjs`;
            const wasmUrl = `${ORT_WASM_CDN}ort-wasm-simd-threaded.asyncify.wasm`;
            const [mjsResp, wasmResp] = await Promise.all([
              fetch(mjsUrl, { signal: pageAbortController.signal }),
              fetch(wasmUrl, { signal: pageAbortController.signal }),
            ]);
            if (!mjsResp.ok) throw new Error(`ONNX Runtime モジュールの取得に失敗しました (HTTP ${mjsResp.status})`);
            if (!wasmResp.ok) throw new Error(`ONNX Runtime WASM 本体の取得に失敗しました (HTTP ${wasmResp.status})`);
            const [mjsText, wasmBuf] = await Promise.all([mjsResp.text(), wasmResp.arrayBuffer()]);
            assertPageActive();
            revokeOrtMjsBlobUrl();
            ortMjsBlobUrl = URL.createObjectURL(new Blob([mjsText], { type: 'text/javascript' }));
            runtime.env.wasm.wasmPaths = { mjs: ortMjsBlobUrl };
            runtime.env.wasm.wasmBinary = wasmBuf;
            ortWebGpuAssetsReady = true;
          }
        } else {
          runtime.env.wasm.wasmPaths = ORT_WASM_CDN;
        }
        state.loadedOrtBundle = bundle;
        return runtime;
      })().catch((err) => {
        if (!ortWebGpuAssetsReady) revokeOrtMjsBlobUrl();
        ortPromise = null;
        throw err;
      });
    }
    return ortPromise;
  }

  function probeWebGpuOnce() {
    if (!webGpuProbePromise) {
      webGpuProbePromise = (async () => {
        if (!ENV.allowWebGpu || (ENV.isMobile && !ENABLE_MOBILE_WEBGPU)) {
          return { available: false, reason: ENV.webGpuDisabledReason };
        }
        try {
          assertPageActive();
          const gpu = navigator.gpu;
          if (!gpu) return { available: false, reason: 'このブラウザまたは実行環境は WebGPU に対応していません' };
          const adapter = await gpu.requestAdapter();
          assertPageActive();
          if (!adapter) return { available: false, reason: 'GPU アダプタを取得できませんでした' };

          const limits = adapter.limits;
          const desiredBinding = Math.min(limits?.maxStorageBufferBindingSize || 0, MAX_GPU_BUFFER_BYTES);
          const desiredBuffer = Math.min(limits?.maxBufferSize || 0, MAX_GPU_BUFFER_BYTES);
          if (ENV.isMobile && Math.min(desiredBinding, desiredBuffer) < MIN_MOBILE_GPU_BUFFER_BYTES) {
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
          try {
            device = await withWebGpuGuard(
              'probe',
              () => adapter.requestDevice({ requiredFeatures, requiredLimits }),
              (dev) => dev?.destroy?.()
            );
          } catch (reqErr) {
            assertPageActive();
            if (ENV.isMobile) {
              return {
                available: false,
                reason: webGpuFailureReason || `WebGPU デバイスを要求した設定で取得できなかったため、WASM で実行します (${errorMessage(reqErr)})`,
              };
            }
            console.warn('[kuzushiji-demo] WebGPU requiredLimits request failed; retrying default device:', reqErr);
            device = await adapter.requestDevice();
          }
          if (pageDisposed) {
            device.destroy();
            assertPageActive();
          }
          const actualBinding = device.limits?.maxStorageBufferBindingSize || 0;
          const actualBuffer = device.limits?.maxBufferSize || 0;
          if (ENV.isMobile && Math.min(actualBinding, actualBuffer) < MIN_MOBILE_GPU_BUFFER_BYTES) {
            device.destroy();
            return { available: false, reason: 'GPU デバイスのバッファ上限が 128 MiB 未満のため、WASM で実行します' };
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
          const reason = errorMessage(err);
          webGpuFailureReason ||= reason;
          maybeDestroyUnusedWebGpuDevice();
          return { available: false, reason };
        }
      })();
    }
    return webGpuProbePromise;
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
    if (webGl.suspended) return Promise.reject(webGlAbortError());
    if (!webGl.initPromise) {
      const generation = webGl.generation;
      webGl.initPromise = initWebGlBackend(generation, signal).catch((err) => {
        // ページ離脱で資源を解放した後に起きたエラーは中止として扱い、WebGL を無効化しません。
        assertWebGlCurrent(generation);
        if (err?.name !== 'AbortError') failWebGl(errorMessage(err));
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
    const fetchOk = async (name) => {
      checkAbort(signal);
      const resp = await fetch(`${dir}${name}`, { signal });
      checkAbort(signal);
      if (!resp.ok) throw new Error(`${label} の TF.js モデル取得に失敗しました (${name}: HTTP ${resp.status})`);
      return resp;
    };
    const manifest = await (await fetchOk('model.json')).json();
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
    let failed = false;
    const worker = async () => {
      while (next < paths.length && !failed) {
        const index = next++;
        try {
          buffers[index] = await (await fetchOk(paths[index])).arrayBuffer();
        } catch (err) {
          failed = true;
          throw err;
        }
        checkAbort(signal);
        if (failed) return;
        bytes += buffers[index].byteLength;
        done++;
        showOverlay(
          `${label} をダウンロードしています（WebGL 用）`,
          `${(bytes / 1e6).toFixed(1)} MB（${done} / ${paths.length} ファイル）`,
          basePct + spanPct * (done / paths.length)
        );
      }
    };
    await Promise.all(Array.from({ length: Math.min(4, paths.length) }, worker));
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
  function expectedWebGlOutputs(key, feeds) {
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
    const expected = expectedWebGlOutputs(key, feeds);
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
        if (!(data instanceof Float32Array) || data.length !== shape.reduce((a, b) => a * b, 1)) {
          throw new Error(`${STAGE_LABELS[key]}の WebGL 出力 ${name} を読み戻せませんでした`);
        }
        if (!isAllFinite(data)) throw new Error(`${STAGE_LABELS[key]}の WebGL 出力 ${name} に非有限値が含まれています`);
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
    if (webGl.failureReason || err?.name === 'AbortError') return;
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
    await ensureOrtLoaded('ort.wasm.min.js');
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
    let reason = webGl.pinned ? webGl.pinNote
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
        if (err?.name === 'AbortError') throw err;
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
      if (err?.name === 'AbortError') throw err;
      checkAbort(signal);
      throw new Error(`${label}（${reason} / WASM: ${errorMessage(err)}）`);
    }
    state.backends[key] = 'wasm';
    state.fallbackReasons[key] = reason;
    return session;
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
    let reason = webGpuProbe.reason || webGpuFailureReason;
    if (webGpuProbe.available && webGpuDevice && !webGpuFailureReason) {
      try {
        showOverlay(`${label} を WebGPU で初期化しています`, 'シェーダと重みを準備中...', 96);
        try {
          const env = window.ort.env?.webgpu;
          if (env) {
            env.device = webGpuDevice;
            env.validateInputContent = false;
          }
        } catch (err) {
          console.warn('[kuzushiji-demo] WebGPU の環境設定を変更できませんでした:', err);
        }
        const provider = { name: 'webgpu', device: webGpuDevice };
        if (ENV.isMobile) {
          // ORT 1.31.1 の disabled は、送信前の GPU バッファも解放してしまいます。
          provider.storageBufferCacheMode = 'lazyRelease';
          if (key === 'det') provider.preferredLayout = 'NHWC';
        }
        const session = await withWebGpuGuard(
          key,
          () => window.ort.InferenceSession.create(bytes, {
            executionProviders: [provider],
            graphOptimizationLevel: 'all',
          }),
          (sess) => releaseSession(sess)
        );
        if (webGpuFailureReason || pageDisposed) {
          await releaseSession(session);
          assertPageActive();
          throw new Error(webGpuFailureReason);
        }
        state.backends[key] = 'webgpu';
        state.fallbackReasons[key] = '';
        releasePreloadedWasmBinary();
        return session;
      } catch (err) {
        assertPageActive();
        reason = errorMessage(err);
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
          // モバイルは WebGPU を一切参照せず、WebGL（TF.js）→ WASM（ORT）の順で段ごとに用意します。
          const mobileSession = await createMobileSession(key, label, basePct, spanPct, signal);
          if (signal.aborted) {
            await releaseSession(mobileSession);
            checkAbort(signal);
          }
          state.sessions[key] = mobileSession;
          updateBackendReadout();
          return mobileSession;
        }
        const webGpuProbe = await probeWebGpuOnce();
        assertPageActive();
        const canUseWebGpuNow = !(ENV.isMobile && !ENABLE_MOBILE_WEBGPU) &&
          webGpuProbe.available && webGpuDevice && !webGpuFailureReason;
        await ensureOrtLoaded(canUseWebGpuNow ? 'ort.webgpu.min.js' : 'ort.wasm.min.js');
        assertPageActive();
        const bytes = await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct, signal);
        const session = await createSessionWithFallback(bytes, key, label, webGpuProbe);
        if (pageDisposed) {
          await releaseSession(session);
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
      ortFeeds[name] = new window.ort.Tensor(feed.type, feed.data, feed.dims);
    }
    return ortFeeds;
  }

  /**
   * @param {Stage} key
   * @param {Record<string, CpuInput>} feeds 段の再試行が終わるまで呼び出し側が保持する CPU 入力
   */
  async function runSessionWithFallback(key, signal, feeds, readOutputs, cleanupResult = null) {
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
        const runMs = performance.now() - started;
        checkAbort(signal);
        return await readOutputs(outputs, runMs);
      } finally {
        Object.values(outputs).forEach(disposeTensor);
        if (ortFeeds) Object.values(ortFeeds).forEach(disposeTensor);
      }
    };
    if (session.isWebGl) return runWebGlStageWithFallback(key, signal, session, run, cleanupResult);
    if (state.backends[key] !== 'webgpu') return run(session);

    try {
      if (webGpuFailureReason) throw new Error(webGpuFailureReason);
      return await withWebGpuGuard(
        key,
        async () => {
          const result = await run(session);
          if (pageDisposed || webGpuFailureReason) {
            cleanupResult?.(result);
            assertPageActive();
            throw new Error(webGpuFailureReason);
          }
          return result;
        },
        (res) => cleanupResult?.(res)
      );
    } catch (err) {
      assertPageActive();
      const msg = webGpuFailureReason || errorMessage(err);
      console.warn(`[kuzushiji-demo] WebGPU run() failed for ${key}, retrying on WASM:`, err);
      state.sessions[key] = null;
      state.backends[key] = null;
      await releaseSession(session);
      maybeDestroyUnusedWebGpuDevice();
      assertPageActive();
      const { label, basePct, spanPct } = MODEL_LOAD[key];
      const bytes = (key === 'det' ? null : state.modelBytes[key]) ??
        await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct, signal);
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
  async function runWebGlStageWithFallback(key, signal, session, run, cleanupResult) {
    let webGlMessage;
    try {
      if (webGl.failureReason) throw new Error(webGl.failureReason);
      return await withWebGlGuard(key, signal, () => run(session), (res) => cleanupResult?.(res));
    } catch (err) {
      checkAbort(signal);
      if (err?.name === 'AbortError') throw err;
      escalateWebGlFailure(err);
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
      const wasmSession = await createOrtWasmSessionFor(key, label, basePct, spanPct, signal, 'WebGL エラーのため WASM で再試行します。');
      state.sessions[key] = wasmSession;
      state.backends[key] = 'wasm';
      updateBackendReadout();
      return await run(wasmSession);
    } catch (wasmErr) {
      checkAbort(signal);
      if (wasmErr?.name === 'AbortError') throw wasmErr;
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

  /**
   * Run Stage 2 (Char GNN) + Stage 3 (Col Transformer) + JS graph/chain/beam on a thresholded prefix.
   */
  async function executeReadingOrder(activeBoxes, activeRoiSlice, newW, newH, signal) {
    const n = activeBoxes.length;
    const breakdown = { knnMs: 0, charGnnMs: null, chainsMs: 0, colInMs: 0, colTfMs: null, beamMs: 0, totalMs: 0 };
    const tTotal0 = performance.now();

    if (n === 0) {
      return { orderedDetections: [], columns: [], breakdown };
    }
    if (n === 1) {
      const only = { ...activeBoxes[0], order: 1, col: 1, posInCol: 1, colSize: 1 };
      return { orderedDetections: [only], columns: [[0]], breakdown };
    }

    await ensureSession('charGnn', signal);
    checkAbort(signal);

    // 1. JS k-NN graph & character geometric features
    const tKnn0 = performance.now();
    const graph = RO.buildCharGraphAndGeo(activeBoxes, newW, newH, KNN_K);
    breakdown.knnMs = performance.now() - tKnn0;

    // 2. Stage 2: Char GNN ONNX
    const tChar0 = performance.now();
    /** @type {Record<string, CpuInput>} */
    const charFeeds = {
      roi_pooled: { type: 'float32', data: new Float32Array(activeRoiSlice), dims: [n, ROI_DIM] },
      node_geo: { type: 'float32', data: graph.nodeGeo, dims: [n, 67] },
      knn_idx: { type: 'int32', data: graph.knnIdx, dims: [n, KNN_K] },
      knn_valid_f: { type: 'float32', data: graph.knnValidF, dims: [n, KNN_K] },
      edge_attr: { type: 'float32', data: graph.edgeAttr, dims: [n, KNN_K, 10] },
    };
    const { charHData, nextLogitsData } = await runSessionWithFallback('charGnn', signal, charFeeds, async (outputs) => ({
      charHData: await copyAndDisposeOutput(signal, outputs, 'char_h'),
      nextLogitsData: await copyAndDisposeOutput(signal, outputs, 'next_logits'),
    }));
    checkAbort(signal);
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
      await ensureSession('colTf', signal);
      checkAbort(signal);

      // 4. JS Column geometric inputs
      const tCi0 = performance.now();
      const ci = RO.buildColumnInputs(chains, activeBoxes, newW, newH);
      breakdown.colInMs = performance.now() - tCi0;

      // 5. Stage 3: Column Pooling + Column Transformer ONNX
      const tCol0 = performance.now();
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
      const { colTransData, colOrderAData } = await runSessionWithFallback('colTf', signal, colFeeds, async (outputs) => ({
        colTransData: await copyAndDisposeOutput(signal, outputs, 'col_trans_logits'),
        colOrderAData: await copyAndDisposeOutput(signal, outputs, 'col_order_a'),
      }));
      checkAbort(signal);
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

    const tag = (key) => state.backends[key] === 'webgpu' ? 'GPU' : state.backends[key] === 'webgl' ? 'WebGL' : 'WASM';
    const detDetail = `内訳: 検出 ${Math.round(page.detInferMs).toLocaleString('ja-JP')} ms [${tag('det')}]`;
    if (state.lastRoTiming) {
      const b = state.lastRoTiming;
      const gnnTotal = Math.round(page.roiAllMs + b.totalMs);
      const details = [];
      if (b.charGnnMs !== null) details.push(`文字GNN ${Math.round(b.charGnnMs)} ms [${tag('charGnn')}]`);
      if (b.colTfMs !== null) details.push(`列TF ${Math.round(b.colTfMs)} ms [${tag('colTf')}]`);
      const roDetail = details.length ? details.join(' / ') : `JS ${gnnTotal} ms`;
      el.metricInferMs.title =
        `前処理 ${Math.round(page.preprocessMs)} ms / 検出 ${Math.round(page.detInferMs)} ms / ` +
        `読み順計 ${gnnTotal} ms（RoI ${Math.round(page.roiAllMs)} + kNN ${Math.round(b.knnMs)} + ` +
        `文字GNN ${Math.round(b.charGnnMs)} + 列TF ${Math.round(b.colTfMs)} + ビーム ${Math.round(b.beamMs)} ms）`;
      el.timingBreakdown.textContent = `${detDetail} ＋ 読み順 ${gnnTotal.toLocaleString('ja-JP')} ms（${roDetail}）`;
    } else {
      el.metricInferMs.title = `前処理 ${Math.round(page.preprocessMs)} ms / 検出 ${Math.round(page.detInferMs)} ms`;
      el.timingBreakdown.textContent = detDetail;
    }

    window.__KUZUSHIJI_DEMO_STATE__ = {
      env: { ...ENV },
      backend: state.backends.det,
      backends: { ...state.backends },
      fallbackReasons: { ...state.fallbackReasons },
      loadedOrtBundle: state.loadedOrtBundle,
      get guardState() { return readWebGpuGuard(); },
      get webGpuFailureReason() { return webGpuFailureReason; },
      get webGl() { return webGlDiagnostics(); },
      get webGlGuardState() {
        return { pin: readWebGlPin().record, inflight: collectWebGlInflights().entries.map((e) => e.record) };
      },
      get orderedBoxes() {
        return state.currentDetections.map((b) => ({ order: b.order, col: b.col, x: b.x, y: b.y, w: b.w, h: b.h, score: b.score }));
      },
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
  }

  /**
   * Single-flight threshold update & reading-order execution (prevents concurrent ORT session.run()).
   */
  async function applyThresholdAndReadingOrder(thresh, signal = imagePageSignal()) {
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
      if (state.readingOrderAvailable) {
        try {
          const roiSlice = page.allRoiPooled.subarray(0, count * ROI_DIM);
          result = await executeReadingOrder(activeBoxes, roiSlice, page.newW, page.newH, signal);
          checkAbort(signal);
        } catch (err) {
          if (signal.aborted) {
            if (!state.isRunning && !pageDisposed) {
              updateBackendReadout();
              el.hoverInfo.textContent = 'ページを離れたため読み順推定を中止しました。「再推論」で再実行できます';
            }
            return;
          }
          if (err?.name === 'AbortError') throw err;
          console.warn('[kuzushiji-demo] Reading-order failed; degrading to detection-only:', err);
          state.readingOrderAvailable = false;
          state.readingOrderError = errorMessage(err);
          maybeDestroyUnusedWebGpuDevice();
        }
      }
      state.hoveredIndex = -1;
      state.currentDetections = result?.orderedDetections ?? activeBoxes;
      state.currentColumns = result?.columns ?? [];
      state.lastRoTiming = result?.breakdown ?? null;
      if (result && ((result.breakdown.charGnnMs !== null && state.backends.charGnn === 'webgpu') ||
        (result.breakdown.colTfMs !== null && state.backends.colTf === 'webgpu'))) {
        markWebGpuPageSucceeded();
      }
      el.hoverInfo.textContent = result ? 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します'
        : 'ボックスにカーソルを合わせるとスコアを表示します';
      state.appliedThresh = thresh;
      updateBackendReadout();
      updateMetricsAndTelemetry(thresh);
      renderCanvas();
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
    state.retryDetectionOnInput = false;
    state.hasError = false;
    el.rerunBtn.disabled = true;
    // Release previous page's cached tensors before starting new inference
    state.cachedPage = null;

    let prep = null;
    try {
      if (RO && !state.readingOrderAvailable) {
        state.readingOrderAvailable = true;
        state.readingOrderError = '';
      }
      await ensureSession('det', signal);
      checkAbort(signal);
      updateBackendReadout();
      const backendLabel = state.backends.det === 'webgpu' ? 'WebGPU'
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

      el.metricTensor.textContent = `${prep.padW}×${prep.padH}`;

      const detRes = await runSessionWithFallback(
        'det', signal,
        { images: prep.input },
        async (outputs, runMs) => {
          const tRead0 = performance.now();
          const [, , fh, fw] = outputs.hm_logits.dims;
          const hmData = await copyAndDisposeOutput(signal, outputs, 'hm_logits');
          const whData = await copyAndDisposeOutput(signal, outputs, 'wh');
          const offData = await copyAndDisposeOutput(signal, outputs, 'off');
          let featData = null;
          let featTensor = null;
          if (outputs.feat && state.readingOrderAvailable) {
            const isGpuFeat = outputs.feat.location === 'gpu-buffer';
            featData = await outputs.feat.getData(); // GPU 読み戻しはガード内で実行し、特徴マップ自体は複製しない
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
      prep.input = null;

      let allCandidates;
      let allRoiPooled = new Float32Array(0);
      let roiAllMs = 0;
      const detInferMs = detRes.detInferMs;
      try {
        checkAbort(signal);
        allCandidates = decodeCenterNetPeaks(
          detRes.hmData,
          detRes.whData,
          detRes.offData,
          detRes.fh,
          detRes.fw,
          prep.newW,
          prep.newH,
          prep.scale,
          MIN_SLIDER_THRESH,
          prep.origW,
          prep.origH
        );
        if (detRes.featData && state.readingOrderAvailable && allCandidates.length > 0) {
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

      const thresh = parseFloat(el.threshSlider.value);
      state.pendingRoThresh = null;
      await applyThresholdAndReadingOrder(thresh, signal);
      checkAbort(signal);
      assertPageActive();
      const timing = state.lastRoTiming;
      if (!state.readingOrderError && (state.backends.det === 'webgpu' ||
        (timing?.charGnnMs != null && state.backends.charGnn === 'webgpu') ||
        (timing?.colTfMs != null && state.backends.colTf === 'webgpu'))) {
        markWebGpuPageSucceeded();
      }
      updateBackendReadout();
      hideOverlay();
    } catch (err) {
      if (pageDisposed) return;
      if (signal.aborted || err?.name === 'AbortError') {
        // BFCache への退避で WebGL 資源を解放したため中止しました。復帰後に再推論できます。
        updateBackendReadout();
        hideOverlay();
        el.hoverInfo.textContent = 'ページを離れたため推論を中止しました。「再推論」で再実行できます';
        return;
      }
      console.error('[kuzushiji-demo] Inference failed:', err);
      reportError('推論エラー', err, '推論エラーが発生しました');
    } finally {
      state.isRunning = false;
      el.rerunBtn.disabled = pageDisposed || !state.currentImage;
      startPendingInput();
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

  function startPendingInput() {
    if (isImageBusy() || webGl.suspended) return;
    const next = takePendingExternalLoad();
    const thresh = state.pendingRoThresh;
    state.pendingRoThresh = null;
    // 新しい画像は現在のスライダー値で推論するため、前の画像での再計算は不要です。
    if (next) next.resolve(next.load());
    else if (thresh !== null) {
      if (state.cachedPage) void applyThresholdAndReadingOrder(thresh);
      else if (state.retryDetectionOnInput) void runInferenceOnCurrentImage();
    }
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
    return !ingressReady || pageDisposed || isLoadingImage || state.isRunning || state.roRunning;
  }

  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = null;
    }
  }

  async function loadSourceImage(src, meta, signal, pageSignal = imagePageSignal()) {
    assertPageActive();
    isLoadingImage = true;
    el.rerunBtn.disabled = true;
    const scoped = createScopedSignal(signal, pageSignal);
    let createdObjectUrl = null;
    try {
      const img = await loadImageFromUrl(src, scoped.signal);
      checkAbort(scoped.signal);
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
        throw abortReason(scoped.signal);
      }
      if (wasDownscaled) {
        revokeObjectUrl();
        state.objectUrl = createdObjectUrl;
        createdObjectUrl = null;
      }

      state.retryDetectionOnInput = false;
      state.appliedThresh = parseFloat(el.threshSlider.value);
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
      throw abortReason(signal);
    }

    const objectUrl = URL.createObjectURL(blob);
    try {
      const resizedImg = await loadImageFromUrl(objectUrl, signal);
      if (pageDisposed || signal?.aborted) {
        URL.revokeObjectURL(objectUrl);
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
      const cleanup = () => {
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
        reject(new Error(`画像の読み込みに失敗しました: ${src}`));
      };
      img.src = src;
    });
  }

  function imagePageSignal() {
    return isMobile ? webGl.lifetime.signal : pageAbortController.signal;
  }

  async function selectSample(sample, notify = true, signal = imagePageSignal()) {
    if (signal.aborted) return;
    if (notify) {
      window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', {
        detail: { kind: 'sample', sampleId: sample.id },
      }));
    }
    if (isImageBusy()) return queueImageLoad(() => selectSample(sample, false, signal), signal);
    revokeObjectUrl();
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta, mimeType: 'image/jpeg' }, signal);
      if (signal.aborted) return;
      state.selectedSampleId = sample.id;
      updateSampleRadioUI();
      await runInferenceOnCurrentImage(signal);
    } catch (err) {
      if (signal.aborted) return;
      reportError('画像読込エラー', err, '画像読込エラー');
      startPendingInput();
    }
  }

  async function handleUserFile(file, customMeta = null, signal, notify = true, pageSignal = imagePageSignal()) {
    if (!file || pageSignal.aborted || signal?.aborted) return { superseded: true };
    if (!file.type.startsWith('image/')) {
      showOverlay('未対応のファイル形式です', 'JPEG・PNG・WebP などの画像ファイルを選択してください。');
      return;
    }
    const kind = customMeta?.kind || 'file';
    if (notify && kind === 'file') {
      window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', { detail: { kind } }));
    }
    if (isImageBusy()) {
      return queueImageLoad(() => handleUserFile(file, customMeta, signal, false, pageSignal), signal || pageSignal);
    }
    try {
      revokeObjectUrl();
      state.objectUrl = URL.createObjectURL(file);
      await loadSourceImage(state.objectUrl, {
        title: customMeta?.title || file.name,
        source: customMeta?.source || `ローカル画像（${(file.size / 1024).toFixed(1)} KB）`,
        mimeType: file.type,
      }, signal, pageSignal);
      if (pageSignal.aborted || signal?.aborted) return { superseded: true };
      state.selectedSampleId = null;
      updateSampleRadioUI();
      if (kind !== 'file') {
        window.dispatchEvent(new CustomEvent('kuzushiji:sourcechange', { detail: { kind } }));
      }
      await runInferenceOnCurrentImage(pageSignal);
    } catch (err) {
      if (pageSignal.aborted || signal?.aborted) return { superseded: true };
      reportError('画像読込エラー', err, '画像読込エラー');
      return { failed: true };
    } finally {
      startPendingInput();
    }
  }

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

  function bindEvents() {
    el.threshSlider.value = DEFAULT_SCORE_THRESH.toFixed(2);
    el.threshValue.textContent = DEFAULT_SCORE_THRESH.toFixed(2);

    el.threshSlider.addEventListener('input', () => {
      const v = parseFloat(el.threshSlider.value);
      el.threshValue.textContent = v.toFixed(2);
      if (imagePageSignal().aborted) return;
      state.pendingRoThresh = v;
      startPendingInput();
    });

    el.toggleBoxes.addEventListener('change', renderCanvas);
    el.toggleOrder.addEventListener('change', renderCanvas);
    el.togglePath.addEventListener('change', renderCanvas);
    el.toggleScores.addEventListener('change', renderCanvas);
    el.rerunBtn.addEventListener('click', () => runInferenceOnCurrentImage());
    el.webgpuRetryBtn.addEventListener('click', retryWebGpuFromPin);
    el.webglRetryBtn.addEventListener('click', retryWebGlFromPin);
    compactLandscapeQuery?.addEventListener?.('change', () => {
      if (!state.hasError && !state.isRunning && !state.roRunning && state.cachedPage) {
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
    const signal = imagePageSignal();
    const sample = SAMPLES[0];
    updateBackendReadout();
    showOverlay('サンプル画像を読み込んでいます', sample.title);
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta, mimeType: 'image/jpeg' }, signal);
      if (signal.aborted) return;
      updateBackendReadout();
      hideOverlay();
      el.rerunBtn.disabled = false;
      el.hoverInfo.textContent = 'サンプルを選択するか「再推論」を押すと推論を開始します（初回推論時にモデルを読み込みます）';
    } catch (err) {
      if (signal.aborted) return;
      reportError('画像読込エラー', err, '画像読込エラー');
    } finally {
      startPendingInput();
    }
  }

  window.addEventListener('pagehide', (event) => {
    if (isMobile) {
      // 正常な離脱は異常終了と区別するため、自タブの WebGL 実行中印を解除します（他タブの固定・印は残します）。
      if (activeWebGlOp) {
        finishWebGlOp(activeWebGlOp);
      }
      // BFCache へ入る場合も含め、新規 GPU 操作を止めて WebGL 資源を解放します。
      webGl.suspended = true;
      if (state.isRunning && !state.cachedPage) state.retryDetectionOnInput = true;
      if (state.isRunning || state.roRunning || state.pendingRoThresh !== null) {
        el.threshSlider.value = el.threshValue.textContent = state.appliedThresh.toFixed(2);
      }
      state.pendingRoThresh = null;
      webGl.lifetime.abort(webGlAbortError());
      takePendingExternalLoad()?.resolve({ superseded: true });
      teardownWebGl();
    }
    if (event.persisted) return;
    if (activeGuardOp && isMobile && !ENV.forceWasmParam) {
      const op = activeGuardOp;
      activeGuardOp = null;
      disarmActiveGuardOp(op);
    }
    pageDisposed = true;
    if (!pageAbortController.signal.aborted) {
      pageAbortController.abort(new DOMException('ページの終了に伴い処理を中止しました', 'AbortError'));
    }
    takePendingExternalLoad()?.resolve({ superseded: true });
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
    void Promise.all(releases).then(destroyWebGpuDevice);
  });
  window.addEventListener('pageshow', (event) => {
    // BFCache からの復帰: WebGL は次の推論時に遅延再初期化します。
    if (event.persisted && !pageDisposed && webGl.suspended) {
      webGl.lifetime = new AbortController();
      webGl.suspended = false;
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
    if (event.reason?.name === 'AbortError') return;
    reportError('実行時エラー', event.reason);
  });

  // 起動時のロック待ちにも通常の入力と同じキューを使い、最後に届いた画像だけを処理します。
  bindFileEvents();
  window.KuzushijiImageIngress = { isBusy: isImageBusy, loadBlob: loadIngressBlob };
  const ENV = await detectRuntimeEnv();
  if (pageDisposed) return;
  window.__KUZUSHIJI_RUNTIME_ENV__ = Object.freeze({ ...ENV });
  webGl.pinned = ENV.webGlPinnedWasm;
  webGl.pinId = ENV.webGlPinnedId;
  webGl.pinTs = ENV.webGlPinnedTs;
  webGl.pinNote = ENV.webGlDisabledReason;
  buildSampleList();
  bindEvents();
  ingressReady = true;
  if (webGl.suspended) return;
  if (pendingExternalLoad) startPendingInput();
  else if (!state.selectedSampleId) updateBackendReadout();
  else if (ENV.isMobile) showInitialSample();
  else selectSample(SAMPLES[0]);
})();
