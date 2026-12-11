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
 * デスクトップは WebGPU を優先します。モバイル環境（iOS / iPadOS / Android）では WebGPU を試みず WASM（CPU）で実行します。
 * 既存の GPU クラッシュ検知安全網と実行先表示は WebGL 化フェーズでも流用できるよう保持しています。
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
  const MOBILE_WEBGPU_DISABLED_REASON = 'モバイル環境では安定性のため WebGPU を使用せず WASM（CPU）で実行します';
  const ENABLE_MOBILE_WEBGPU = false;
  /** @typedef {'det' | 'charGnn' | 'colTf'} Stage */
  /** @typedef {'localStorage' | 'sessionStorage'} GuardStorageName */
  /** @typedef {{status: 'inflight' | 'ok' | 'pinned_wasm' | 'cleared', stage?: Stage | 'probe', tabId?: string, opId?: string, pinId?: string, ts?: number, prevOk?: boolean}} GuardRecord */
  const STAGE_LABELS = { det: '検出', charGnn: '文字 GNN', colTf: '列 TF' };
  /** @type {Stage[]} */
  const STAGES = ['det', 'charGnn', 'colTf'];
  /** @type {GuardStorageName[]} */
  const GUARD_STORAGE_ORDER = ['localStorage', 'sessionStorage'];
  const compactLandscapeQuery = typeof window.matchMedia === 'function' ? window.matchMedia('(max-height: 540px)') : null;
  let THIS_TAB_ID = '';
  /** @type {{opId: string, storageName: GuardStorageName, stage: Stage | 'probe', prevOk: boolean, ts: number} | null} */
  let activeGuardOp = null;
  const ENV = detectRuntimeEnv();
  window.__KUZUSHIJI_RUNTIME_ENV__ = Object.freeze({ ...ENV });

  function makeUniqueId() {
    return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  }

  function detectRuntimeEnv() {
    const ua = navigator.userAgent;
    const isIOS = /iPad|iPhone|iPod/i.test(ua) ||
      (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    const isMobile = isIOS || navigator.userAgentData?.mobile === true ||
      /Android|Mobile|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua);
    const params = new URLSearchParams(window.location.search);
    const forceWasmParam = params.get('webgpu') === '0' || params.get('wasm') === '1';
    let webGpuStorageBlocked = false;
    let webGpuPinnedWasm = false;
    let webGpuPinnedId = '';
    let webGpuPinnedTs = 0;
    let webGpuDisabledReason = forceWasmParam
      ? 'URL の指定により WASM（CPU）で実行します'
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
      ortBundle: allowWebGpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js',
      wasmNumThreads,
    };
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

  function initTabId() {
    const freshId = makeUniqueId();
    let existing = '';
    try {
      existing = window.sessionStorage.getItem(TAB_ID_KEY) || '';
    } catch {
      return { tabId: '', clonedFromTabId: '' };
    }
    const navEntry = performance.getEntriesByType?.('navigation')?.[0];
    const navType = navEntry?.type || '';
    let historyTabId = '';
    try {
      historyTabId = window.history.state?.kuzushijiTabId || '';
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
      window.sessionStorage.setItem(TAB_ID_KEY, id);
    } catch {
      return { tabId: '', clonedFromTabId: '' };
    }
    try {
      const prevState = window.history.state && typeof window.history.state === 'object' ? window.history.state : {};
      if (prevState.kuzushijiTabId !== id) {
        window.history.replaceState({ ...prevState, kuzushijiTabId: id }, '');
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
        let key;
        try {
          key = storage.key(i);
        } catch {
          continue;
        }
        if (!key || !key.startsWith(prefix)) continue;
        const res = readKeyDetailed(name, key);
        if (!res.ok || !res.value) continue;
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

  function resetResultMetrics() {
    el.metricCount.textContent = '-';
    el.metricInferMs.textContent = '-';
    el.metricInferMs.title = '';
    el.metricTensor.textContent = '-';
    el.metricBackend.textContent = ENV.webGpuPinnedWasm ? 'WASM (固定)' : '-';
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
    return `モバイル: 入力長辺 ${ENV.detLongSide}px、余白を加える前の面積は ${ENV.maxMobilePixels.toLocaleString('ja-JP')} 画素まで。WASM は ${ENV.wasmNumThreads} スレッド。`;
  }

  function updateBackendReadout() {
    const { det, charGnn, colTf } = state.backends;
    const detectionOnly = Boolean(det && !state.readingOrderAvailable);
    const providers = detectionOnly ? [det] : [det, charGnn, colTf];
    const hasWebGpu = providers.includes('webgpu');
    const hasWasm = providers.includes('wasm');
    const allReady = providers.every(Boolean);
    const pinned = ENV.webGpuPinnedWasm;
    const isCompactLandscape = Boolean(compactLandscapeQuery?.matches);
    const stageSummary = STAGES.map((k) => `${STAGE_LABELS[k]}: ${state.backends[k] || '未読込'}`).join(' / ');
    const reasons = new Map();
    for (const key of STAGES) {
      const reason = state.fallbackReasons[key];
      if (!reason || (pinned && reason === PINNED_NOTE)) continue;
      if (!reasons.has(reason)) reasons.set(reason, []);
      reasons.get(reason).push(STAGE_LABELS[key]);
    }
    const notes = [];
    if (pinned) notes.push(PINNED_NOTE);
    el.webgpuRetryBtn.hidden = !ENV.webGpuPinnedWasm;
    el.metricBackend.textContent = pinned ? 'WASM (固定)' : hasWebGpu
      ? (hasWasm ? (isCompactLandscape ? 'GPU/CPU' : 'GPU + WASM') : 'WebGPU')
      : (hasWasm || !ENV.allowWebGpu ? 'WASM (CPU)' : '-');
    el.metricBackend.title = stageSummary;
    if (pinned) {
      setStatus('wasm', PINNED_STATUS);
    } else if (!det) {
      const mode = ENV.allowWebGpu ? 'WebGPU 既定' : (ENV.forceWasmParam ? 'WASM 指定' : 'WASM 既定');
      setStatus(ENV.allowWebGpu ? 'loading' : 'wasm', `待機中（${mode}・推論時にモデル読込）`);
      if (ENV.webGpuDisabledReason) notes.push(`${ENV.webGpuDisabledReason}。`);
    } else if (detectionOnly) {
      setStatus(det, `${hasWebGpu ? 'WebGPU' : 'WASM'}（検出のみ）`);
    } else if (hasWebGpu && hasWasm) {
      const tag = (backend) => backend === 'webgpu' ? 'GPU' : backend === 'wasm' ? 'WASM' : '未';
      setStatus(
        'webgpu',
        isCompactLandscape
          ? 'GPU/WASM 混在'
          : `WebGPU + WASM（検出:${tag(det)} / 文字:${tag(charGnn)} / 列:${tag(colTf)}）`
      );
      notes.push(`${stageSummary}。`);
    } else if (hasWebGpu) {
      setStatus('webgpu', allReady ? 'WebGPU 稼働中（全段 GPU）' : 'WebGPU 稼働中');
      notes.push(allReady ? '検出・読み順推定の全段を WebGPU で実行します。' : '初期化済みのモデルは WebGPU で実行します。');
    } else {
      setStatus(
        'wasm',
        ENV.forceWasmParam ? 'WASM（CPU・URL 指定）' : (ENV.isMobile ? 'WASM（CPU・モバイル）' : 'WASM（CPU フォールバック）')
      );
    }
    if (!det) notes.push('モデルは初回推論時に読み込みます。');
    if (detectionOnly) notes.push(`読み順推定を利用できないため、検出枠だけを表示します（${state.readingOrderError}）。`);
    for (const [reason, labels] of reasons) notes.push(`${labels.join('・')}: ${reason}。`);
    if (ENV.isMobile) notes.push(mobileBackendNote());
    const warning = pinned || detectionOnly || reasons.size || !ENV.allowWebGpu;
    el.backendNote.className = warning ? 'backend-note is-warning' : 'backend-note';
    el.backendNote.textContent = notes.join(' ');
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
  let ortMjsBlobUrl = null;
  let ortScriptInjectedByApp = false;
  let ortWebGpuAssetsReady = false;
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
    if (!webGpuFailureReason) webGpuProbePromise = null;
    device?.destroy();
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

  async function ensureSession(key) {
    if (state.sessions[key]) return state.sessions[key];
    if (!state.sessionPromises[key]) {
      state.sessionPromises[key] = (async () => {
        const { label, basePct, spanPct } = MODEL_LOAD[key];
        setStatus('loading', 'モデル読込中...');
        showOverlay(`${label} を読み込んでいます`, '実行環境とモデルデータを準備中...', basePct);
        const webGpuProbe = await probeWebGpuOnce();
        assertPageActive();
        const canUseWebGpuNow = !(ENV.isMobile && !ENABLE_MOBILE_WEBGPU) &&
          webGpuProbe.available && webGpuDevice && !webGpuFailureReason;
        await ensureOrtLoaded(canUseWebGpuNow ? 'ort.webgpu.min.js' : 'ort.wasm.min.js');
        assertPageActive();
        const bytes = await fetchModelWithProgress(MODEL_URLS[key], label, basePct, spanPct);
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

  async function runSessionWithFallback(key, feeds, readOutputs, cleanupResult = null) {
    assertPageActive();
    const session = state.sessions[key];
    const run = async (activeSession) => {
      const started = performance.now();
      const outputs = await activeSession.run(feeds);
      const runMs = performance.now() - started;
      try {
        assertPageActive();
        return await readOutputs(outputs, runMs);
      } finally {
        Object.values(outputs).forEach(disposeTensor);
      }
    };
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
      maybeDestroyUnusedWebGpuDevice();
      updateBackendReadout();
      return run(wasmSession);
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
    const breakdown = { knnMs: 0, charGnnMs: null, chainsMs: 0, colInMs: 0, colTfMs: null, beamMs: 0, totalMs: 0 };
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
    try {
      const Tensor = window.ort.Tensor;
      const roiCopy = new Float32Array(activeRoiSlice);
      charFeeds.roi_pooled = new Tensor('float32', roiCopy, [n, ROI_DIM]);
      charFeeds.node_geo = new Tensor('float32', graph.nodeGeo, [n, 67]);
      charFeeds.knn_idx = new Tensor('int32', graph.knnIdx, [n, KNN_K]);
      charFeeds.knn_valid_f = new Tensor('float32', graph.knnValidF, [n, KNN_K]);
      charFeeds.edge_attr = new Tensor('float32', graph.edgeAttr, [n, KNN_K, 10]);
      ({ charHData, nextLogitsData } = await runSessionWithFallback('charGnn', charFeeds, async (outputs) => ({
        charHData: await copyAndDisposeOutput(outputs, 'char_h'),
        nextLogitsData: await copyAndDisposeOutput(outputs, 'next_logits'),
      })));
    } finally {
      Object.values(charFeeds).forEach(disposeTensor);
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
      try {
        const Tensor = window.ort.Tensor;
        colFeeds.char_h = new Tensor('float32', charHData, [n, 256]);
        colFeeds.member_mask_f = new Tensor('float32', ci.memberMaskF, [m, n]);
        colFeeds.col_start_idx = new Tensor('int32', ci.colStartIdx, [m]);
        colFeeds.col_end_idx = new Tensor('int32', ci.colEndIdx, [m]);
        colFeeds.col_geo = new Tensor('float32', ci.colGeo, [m, 67]);
        colFeeds.pair_feat = new Tensor('float32', ci.pairFeat, [m, m, 8]);
        colFeeds.trans_keep_mask = new Tensor('float32', ci.transKeepMask, [m + 1, m + 1]);
        ({ colTransData, colOrderAData } = await runSessionWithFallback('colTf', colFeeds, async (outputs) => ({
          colTransData: await copyAndDisposeOutput(outputs, 'col_trans_logits'),
          colOrderAData: await copyAndDisposeOutput(outputs, 'col_order_a'),
        })));
      } finally {
        Object.values(colFeeds).forEach(disposeTensor);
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

    const tag = (key) => state.backends[key] === 'webgpu' ? 'GPU' : 'WASM';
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
            if ((result.breakdown.charGnnMs !== null && state.backends.charGnn === 'webgpu') ||
              (result.breakdown.colTfMs !== null && state.backends.colTf === 'webgpu')) {
              markWebGpuPageSucceeded();
            }
            el.hoverInfo.textContent = 'ボックスにカーソルを合わせると読み順・列番号・スコアを表示します';
          } catch (err) {
            console.warn('[kuzushiji-demo] Reading-order failed; degrading to detection-only:', err);
            state.readingOrderAvailable = false;
            state.readingOrderError = errorMessage(err);
            maybeDestroyUnusedWebGpuDevice();
            updateBackendReadout();
          }
        }
        updateMetricsAndTelemetry(runThresh);
        renderCanvas();
        runThresh = state.pendingRoThresh;
      } while (runThresh !== null);
    } finally {
      state.roRunning = false;
      if (!state.isRunning && !pageDisposed) {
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

      const detRes = await runSessionWithFallback(
        'det',
        { images: prep.tensor },
        async (outputs, runMs) => {
          const tRead0 = performance.now();
          const [, , fh, fw] = outputs.hm_logits.dims;
          const hmData = await copyAndDisposeOutput(outputs, 'hm_logits');
          const whData = await copyAndDisposeOutput(outputs, 'wh');
          const offData = await copyAndDisposeOutput(outputs, 'off');
          let featData = null;
          let featTensor = null;
          if (outputs.feat && state.readingOrderAvailable) {
            const isGpuFeat = outputs.feat.location === 'gpu-buffer';
            featData = await outputs.feat.getData(); // GPU 読み戻しはガード内で実行し、特徴マップ自体は複製しない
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
      disposeTensor(prep.tensor);
      prep.tensor = null;

      let allCandidates;
      let allRoiPooled = new Float32Array(0);
      let roiAllMs = 0;
      const detInferMs = detRes.detInferMs;
      try {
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
      console.error('[kuzushiji-demo] Inference failed:', err);
      reportError('推論エラー', err, '推論エラーが発生しました');
    } finally {
      disposeTensor(prep?.tensor);
      state.isRunning = false;
      el.rerunBtn.disabled = pageDisposed || !state.currentImage;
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
    el.webgpuRetryBtn.addEventListener('click', retryWebGpuFromPin);
    compactLandscapeQuery?.addEventListener?.('change', () => {
      if (!state.hasError && !state.isRunning && !state.roRunning && state.cachedPage) {
        updateBackendReadout();
      }
    });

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
    updateBackendReadout();
    showOverlay('サンプル画像を読み込んでいます', sample.title);
    try {
      await loadSourceImage(sample.src, { title: sample.title, source: sample.meta, mimeType: 'image/jpeg' });
      if (pageDisposed) return;
      updateBackendReadout();
      hideOverlay();
      el.rerunBtn.disabled = false;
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
    if (ENV.isMobile && !ENV.forceWasmParam && activeGuardOp) {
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
