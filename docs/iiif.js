(() => {
  'use strict';

  const TARGET_LONG_EDGE = 1536;
  const ACCEPT = 'application/ld+json, application/json;q=0.9, image/*;q=0.8, */*;q=0.5';
  const ERRORS = {
    E1: 'URL を入力してください（IIIF マニフェスト・info.json・画像直リンク）。',
    E2: 'URL の形式が正しくありません。「https://」から始まる URL を指定してください。',
    E3: 'HTTPS ページからは保護されていない http:// の URL を読み込めません。https:// の URL を指定してください。',
    E4: '直接取得に失敗しました（CORS 制限または通信エラー）。本デモはプロキシを使わずブラウザから直接取得するため、配信元サーバーが CORS（Access-Control-Allow-Origin）を許可していない資料は読み込めません。',
    E6: '未対応のデータ形式です。閲覧ページの HTML ではなく、IIIF マニフェスト（v2 / v3）・info.json・画像直リンクの URL を指定してください。',
    E7: 'このマニフェストには表示可能なページ画像が含まれていません。',
    E8: '資料の取得がタイムアウトしました。通信状態を確認して再度お試しください。',
    E9: '画像の寸法が不明で、配信元のサイズ制限を満たす要求を作れません。',
  };

  class IIIFError extends Error {
    constructor(code, status) {
      super(code === 'E5'
        ? `資料の取得に失敗しました（HTTP ${status}）。URL が正しいか、公開状態をご確認ください。`
        : ERRORS[code]);
      this.code = code;
      this.status = status;
    }
  }

  const byId = (id) => document.getElementById(id);
  const rail = byId('controlRail');
  const form = byId('iiifForm');
  const field = byId('iiifFieldWrap');
  const input = byId('iiifUrlInput');
  const clearBtn = byId('iiifClearBtn');
  const loadBtn = byId('iiifLoadBtn');
  const status = byId('iiifStatus');
  const statusText = byId('iiifStatusText');
  const cancelBtn = byId('cancelIiif');
  const errorBox = byId('iiifError');
  const errorText = byId('iiifErrorText');
  const emptyHint = byId('iiifEmptyHint');
  const panel = byId('iiifManifestPanel');
  const manifestLabel = byId('iiifManifestLabel');
  const manifestMeta = byId('iiifManifestMeta');
  const closeBtn = byId('iiifCloseManifestBtn');
  const prevBtn = byId('iiifPrevBtn');
  const nextBtn = byId('iiifNextBtn');
  const pageInput = byId('iiifPageInput');
  const pageTotal = byId('iiifPageTotal');
  const canvasList = byId('iiifCanvasList');

  let manifest = null;
  let pageIndex = 0;
  /** @type {number | null} 表示画像が開いている資料に属するときだけ設定する。 */
  let displayedIndex = null;
  let canvasButtons = [];
  let currentButton = null;
  let requestId = 0;
  /** @typedef {{id:number, controller:AbortController, signal:AbortSignal, page?:number}} ImageRequest */
  /** @type {ImageRequest | null} */
  let activeRequest = null;

  const asList = (value) => Array.isArray(value) ? value : value == null ? [] : [value];
  const identifier = (value) => typeof value === 'string' ? value : value?.id || value?.['@id'];
  const positive = (value) => Number.isFinite(value) && value > 0 ? value : null;

  function extractLabel(raw, fallback = '') {
    if (typeof raw === 'string') return raw.trim() || fallback;
    if (Array.isArray(raw)) return raw.map((part) => extractLabel(part)).filter(Boolean).join(' / ') || fallback;
    if (!raw || typeof raw !== 'object') return fallback;
    if (Object.hasOwn(raw, '@value')) return extractLabel(raw['@value'], fallback);
    const order = ['ja', 'ja-Latn', 'none', '@none', 'en', ...Object.keys(raw)];
    for (const lang of order) {
      if (!Object.hasOwn(raw, lang)) continue;
      const label = extractLabel(raw[lang]);
      if (label) return label;
    }
    return fallback;
  }

  function validateUrl(text) {
    const raw = text.trim();
    if (!raw) throw new IIIFError('E1');
    let url;
    try {
      url = new URL(raw);
    } catch {
      throw new IIIFError('E2');
    }
    if (!/^https?:\/\//i.test(raw) || !usableUrl(url)) throw new IIIFError('E2');
    checkProtocol(url);
    return url;
  }

  function usableUrl(url) {
    return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password;
  }

  function embeddedUrl(raw, base) {
    if (typeof raw !== 'string' || !raw.trim()) return null;
    try {
      const url = new URL(raw, base);
      if (!usableUrl(url)) return null;
      if (base.protocol === 'https:' && url.protocol === 'http:' && url.hostname === base.hostname) {
        url.protocol = 'https:';
      }
      return url;
    } catch {
      return null;
    }
  }

  function checkProtocol(url) {
    if (window.location.protocol === 'https:' && url.protocol === 'http:') throw new IIIFError('E3');
  }

  function serviceUrl(url) {
    const base = new URL(url);
    base.pathname = base.pathname.replace(/\/+$/, '').replace(/\/info\.json$/i, '').replace(/\/+$/, '');
    base.hash = '';
    return base;
  }

  function servicePath(base, path) {
    const url = new URL(base);
    url.pathname = `${url.pathname.replace(/\/+$/, '')}/${path}`;
    return url;
  }

  /** @param {AbortSignal} signal */
  function checkAbort(signal) {
    if (signal.aborted) throw signal.reason ?? new DOMException('取得を中止しました', 'AbortError');
  }

  /** @param {URL} url @param {AbortSignal} signal @param {string} accept */
  async function fetchResponse(url, signal, accept = ACCEPT) {
    checkAbort(signal);
    checkProtocol(url);
    const controller = new AbortController();
    const cancel = () => controller.abort(signal.reason);
    signal.addEventListener('abort', cancel, { once: true });
    /** @type {number} */
    let timer;
    let timedOut = false;
    const touch = () => {
      checkAbort(controller.signal);
      clearTimeout(timer);
      timer = window.setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, 45000);
    };
    const transfer = async () => {
      touch();
      const res = await fetch(url, { mode: 'cors', credentials: 'omit', headers: { Accept: accept }, signal: controller.signal, referrerPolicy: 'no-referrer' });
      touch();
      if (!res.ok) throw new IIIFError('E5', res.status);
      const type = (res.headers.get('Content-Type') || '').toLowerCase();
      const reader = res.body?.getReader();
      /** @type {Uint8Array[]} */
      const chunks = [];
      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          touch();
          if (done) break;
          chunks.push(value);
        }
      }
      return { type, url: new URL(res.url || url), blob: new Blob(chunks, { type }) };
    };
    try {
      const aborted = new Promise((_, reject) => controller.signal.addEventListener('abort', () => reject(controller.signal.reason), { once: true }));
      return await Promise.race([transfer(), aborted]);
    } catch (err) {
      checkAbort(signal);
      if (timedOut) throw new IIIFError('E8');
      checkAbort(controller.signal);
      controller.abort();
      if (err instanceof TypeError) throw new IIIFError('E4');
      throw err;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', cancel);
    }
  }

  async function readResource(url, signal) {
    const { blob, type, url: responseUrl } = await fetchResponse(url, signal);
    if (type.startsWith('image/')) return { blob, url: responseUrl };
    if (type.includes('text/html')) return { html: true, url: responseUrl };
    const text = await blob.text();
    checkAbort(signal);
    if (text.trimStart().startsWith('<')) return { html: true, url: responseUrl };
    if (type.includes('json') || text.trimStart().startsWith('{')) {
      try {
        return { data: JSON.parse(text), url: responseUrl };
      } catch {
        throw new IIIFError('E6');
      }
    }
    throw new IIIFError('E6');
  }

  function isImageInfo(data) {
    return data?.protocol === 'http://iiif.io/api/image'
      || String(data?.['@context'] || '').includes('iiif.io/api/image')
      || Boolean(positive(data?.width) && positive(data?.height) && identifier(data));
  }

  function isManifestData(data) {
    return Boolean(
      (data?.type === 'Manifest' && Array.isArray(data.items))
      || data?.['@type'] === 'sc:Manifest'
      || Array.isArray(data?.sequences?.[0]?.canvases),
    );
  }

  async function resolveResource(url, signal) {
    const alreadyInfo = /\/info\.json$/i.test(url.pathname.replace(/\/+$/, ''));
    let originalError;
    try {
      const resource = await readResource(url, signal);
      if (resource.blob) return resource;
      if (resource.data && (isManifestData(resource.data) || isImageInfo(resource.data))) return resource;
      originalError = new IIIFError('E6');
    } catch (err) {
      checkAbort(signal);
      if (err?.code === 'E3' || err?.code === 'E8') throw err;
      originalError = err;
    }
    if (alreadyInfo) throw originalError;
    try {
      const resource = await readResource(servicePath(serviceUrl(url), 'info.json'), signal);
      if (isImageInfo(resource.data)) return resource;
    } catch (err) {
      checkAbort(signal);
      if (err?.code === 'E8') throw err;
    }
    throw originalError;
  }

  function imageVersion(service, fallback = 2) {
    const signature = `${service?.type || service?.['@type'] || ''} ${service?.['@context'] || ''} ${asList(service?.profile).filter((item) => typeof item === 'string').join(' ')}`;
    if (/ImageService3|\/image\/3\b/.test(signature)) return 3;
    if (/ImageService2|\/image\/2\b/.test(signature)) return 2;
    return fallback;
  }

  function extractImageCandidates(raw) {
    if (Array.isArray(raw)) return raw.flatMap(extractImageCandidates);
    if (!raw || typeof raw !== 'object') return [];
    const type = raw.type || raw['@type'];
    if (type === 'oa:Choice') {
      return [...extractImageCandidates(raw.default), ...extractImageCandidates(raw.item)];
    }
    if (type === 'Choice') {
      return extractImageCandidates(raw.items);
    }
    if (type === 'SpecificResource' || type === 'oa:SpecificResource') {
      const unwrap = (node) => typeof node === 'string' ? [{ '@id': node }] : extractImageCandidates(node);
      return [...unwrap(raw.source), ...unwrap(raw.full)];
    }
    return [raw];
  }

  function isExplicitImageService(service) {
    if (!service || typeof service !== 'object' || !identifier(service)) return false;
    if (service.protocol === 'http://iiif.io/api/image') return true;
    const sig = `${service.type || service['@type'] || ''} ${service['@context'] || ''} ${asList(service.profile).filter((item) => typeof item === 'string').join(' ')}`;
    return /\bImageService[123]?\b|iiif\.io\/api\/image/i.test(sig);
  }

  function isExplicitNonImageService(service) {
    if (!service || typeof service !== 'object') return true;
    const sig = `${service.type || service['@type'] || ''} ${service['@context'] || ''} ${service.protocol || ''} ${asList(service.profile).filter((item) => typeof item === 'string').join(' ')}`;
    return Boolean(sig.trim()) && !isExplicitImageService(service);
  }

  function imageService(body) {
    const services = asList(body?.service);
    return services.find(isExplicitImageService)
      || services.find((service) => identifier(service) && !isExplicitNonImageService(service));
  }

  function isNonImageBody(body) {
    const type = String(body?.type || body?.['@type'] || '').toLowerCase();
    const format = String(body?.format || '').toLowerCase();
    if (/^(?:audio|sound|video|text|dataset|textualbody|dctypes:sound|dctypes:movingimage|dctypes:text)$/.test(type)) {
      return true;
    }
    if (format && !format.startsWith('image/') && !format.startsWith('application/octet-stream')) {
      return true;
    }
    return false;
  }

  function pickImageCandidate(rawNodes, base) {
    for (const candidate of extractImageCandidates(rawNodes)) {
      if (!candidate || typeof candidate !== 'object' || isNonImageBody(candidate)) continue;
      const service = imageService(candidate);
      const serviceBase = embeddedUrl(identifier(service), base);
      const serviceId = serviceBase ? serviceUrl(serviceBase) : null;
      const directImageUrl = embeddedUrl(identifier(candidate), base);
      if (serviceId || directImageUrl) {
        return { body: candidate, service, serviceId, directImageUrl };
      }
    }
    return { body: null, service: null, serviceId: null, directImageUrl: null };
  }

  function isPaintingAnnotation(ann) {
    const motivations = asList(ann?.motivation).map((m) => String(m || '').toLowerCase());
    return motivations.includes('painting') || motivations.includes('sc:painting');
  }

  function serviceThumbnailUrl(serviceId, service) {
    if (!serviceId || (window.location.protocol === 'https:' && serviceId.protocol !== 'https:')) return null;
    const profile = asList(service?.profile);
    const profileStrings = profile.filter((entry) => typeof entry === 'string');
    const options = [service, ...profile.filter((entry) => entry && typeof entry === 'object')].filter(Boolean);
    const features = options.flatMap((entry) => [...asList(entry.supports), ...asList(entry.extraFeatures)]);
    const hasLevel1Or2 = profileStrings.some((entry) => /\blevel[12]\b/i.test(entry));
    const isLevel0 = !hasLevel1Or2 && profileStrings.some((entry) => /\blevel0\b/i.test(entry));
    if (isLevel0 && !features.includes('sizeByW')) {
      const sizes = options.flatMap((entry) => asList(entry.sizes))
        .filter((s) => positive(s?.width) && positive(s?.height) && Math.max(s.width, s.height) <= 256)
        .sort((a, b) => Math.max(a.width, a.height) - Math.max(b.width, b.height));
      if (!sizes.length) return null;
      const small = sizes[0];
      return servicePath(serviceId, `full/${small.width},${small.height}/0/default.jpg`);
    }
    return servicePath(serviceId, 'full/96,/0/default.jpg');
  }

  function resolveThumbnailUrl(rawThumbnail, serviceId, service, base) {
    for (const item of asList(rawThumbnail)) {
      const direct = embeddedUrl(identifier(item), base);
      if (direct && (window.location.protocol !== 'https:' || direct.protocol === 'https:')) {
        return direct;
      }
      if (item && typeof item === 'object') {
        const thumbSvc = imageService(item);
        const thumbBase = embeddedUrl(identifier(thumbSvc), base);
        if (thumbBase) {
          const url = serviceThumbnailUrl(serviceUrl(thumbBase), thumbSvc);
          if (url) return url;
        }
      }
    }
    return serviceThumbnailUrl(serviceId, service);
  }

  function normalizeCanvas(canvas, index, version, base) {
    let picked = { body: null, service: null, serviceId: null, directImageUrl: null };
    if (version === 3) {
      const annotations = asList(canvas?.items).flatMap((page) => asList(page?.items));
      const paintingOnly = annotations.filter((ann) => !ann?.motivation || isPaintingAnnotation(ann));
      for (const ann of paintingOnly) {
        const match = pickImageCandidate(ann?.body, base);
        if (match.serviceId || match.directImageUrl) {
          picked = match;
          break;
        }
      }
    } else {
      const annotations = asList(canvas?.images);
      const paintingOnly = annotations.filter((ann) => !ann?.motivation || isPaintingAnnotation(ann));
      for (const ann of paintingOnly) {
        const match = pickImageCandidate(ann?.resource, base);
        if (match.serviceId || match.directImageUrl) {
          picked = match;
          break;
        }
      }
    }
    const { body, service, serviceId, directImageUrl } = picked;
    const thumbUrl = resolveThumbnailUrl(canvas?.thumbnail, serviceId, service, base);
    const fallback = `コマ ${index + 1}`;
    const label = extractLabel(canvas?.label, fallback);
    return {
      index,
      id: identifier(canvas),
      label: label === String(index + 1) ? fallback : label,
      width: positive(canvas?.width),
      height: positive(canvas?.height),
      bodyWidth: positive(body?.width),
      bodyHeight: positive(body?.height),
      serviceId,
      serviceVersion: imageVersion(service),
      serviceProfile: service?.profile,
      directImageUrl,
      thumbUrl,
    };
  }

  function parseManifest(data, base) {
    const v2Canvases = data?.sequences?.[0]?.canvases;
    const version = data?.type === 'Manifest' && Array.isArray(data.items) ? 3
      : data?.['@type'] === 'sc:Manifest' || Array.isArray(v2Canvases) ? 2 : 0;
    if (!version) return null;
    const rawCanvases = version === 3 ? data.items : v2Canvases;
    if (!Array.isArray(rawCanvases) || !rawCanvases.length) throw new IIIFError('E7');
    return {
      label: extractLabel(data.label, '無題のマニフェスト'),
      version,
      canvases: rawCanvases.map((canvas, index) => normalizeCanvas(canvas, index, version, base)),
    };
  }

  function imagePlan(info, canvas, base) {
    const infoHasDims = Boolean(positive(info.width) && positive(info.height));
    const bodyHasDims = Boolean(positive(canvas.bodyWidth) && positive(canvas.bodyHeight));
    const width = infoHasDims ? info.width : (bodyHasDims ? canvas.bodyWidth : null);
    const height = infoHasDims ? info.height : (bodyHasDims ? canvas.bodyHeight : null);

    const profile = asList(info.profile ?? canvas.serviceProfile);
    const options = [info, ...profile.filter((entry) => entry && typeof entry === 'object')];
    const limit = (key) => Math.min(Infinity, ...options.map((entry) => positive(entry[key]) || Infinity));
    const maxW = limit('maxWidth');
    const rawMaxH = limit('maxHeight');
    // IIIF Image API v2.1 / v3.0: maxWidth without maxHeight implies maxHeight === maxWidth
    const maxH = Number.isFinite(rawMaxH) ? rawMaxH : maxW;
    const maxArea = limit('maxArea');
    const maxOutW = Math.min(TARGET_LONG_EDGE, maxW);
    const maxOutH = Math.min(TARGET_LONG_EDGE, maxH);
    const fitsBounds = (w, h) => w >= 1 && h >= 1 && w <= maxOutW && h <= maxOutH && w * h <= maxArea;

    const version = imageVersion(info, canvas.serviceVersion);
    const profileStrings = profile.filter((entry) => typeof entry === 'string');
    const features = options.flatMap((entry) => [...asList(entry.supports), ...asList(entry.extraFeatures)]);
    const qualities = options.flatMap((entry) => asList(entry.qualities));
    const formats = options.flatMap((entry) => asList(entry.formats));
    const hasLevel2 = profileStrings.some((entry) => /\blevel2\b/i.test(entry));
    const hasLevel1 = profileStrings.some((entry) => /\blevel1\b/i.test(entry));
    const hasLevel0 = !hasLevel1 && !hasLevel2 && profileStrings.some((entry) => /\blevel0\b/i.test(entry));

    const canSizeByW = hasLevel1 || hasLevel2 || !hasLevel0 || features.includes('sizeByW');
    const canSizeByH = hasLevel1 || hasLevel2 || !hasLevel0 || features.includes('sizeByH');
    const canSizeByWh = hasLevel2 || features.includes('sizeByWh');
    const canSizeByConfinedWh = hasLevel2 || features.includes('sizeByConfinedWh');

    const quality = version === 2 && !qualities.includes('default') && qualities.includes('native') ? 'native' : 'default';
    const format = !formats.length || formats.includes('jpg') ? 'jpg'
      : ['png', 'webp'].find((candidate) => formats.includes(candidate)) || 'jpg';
    const fullSize = version === 3 ? 'max' : 'full';
    const sizes = options.flatMap((entry) => asList(entry.sizes));

    const advertisedId = embeddedUrl(identifier(info), base);
    const service = advertisedId ? serviceUrl(advertisedId) : canvas.serviceId;
    const toUrl = (sizeParam) => servicePath(service, `full/${sizeParam}/0/${quality}.${format}`);

    const candidates = [];
    const seen = new Set();
    const addCandidate = (sizeParam, mode, sizeMeta = null) => {
      const url = toUrl(sizeParam);
      if (seen.has(url.href)) return;
      seen.add(url.href);
      candidates.push({ url, mode, size: sizeMeta });
    };

    // If neither info.json nor image body provides dimensions, NEVER emit full/max.
    // Only use confined !w,h when Level 2 / sizeByConfinedWh guarantees bounded output.
    if (!width || !height) {
      if (canSizeByConfinedWh && Number.isFinite(maxOutW) && Number.isFinite(maxOutH)) {
        const scale = Math.min(1, Math.sqrt(maxArea / (maxOutW * maxOutH)));
        const w = Math.max(1, Math.floor(Math.min(maxArea, maxOutW * scale)));
        const h = Math.max(1, Math.floor(Math.min(maxArea / w, maxOutH * scale)));
        if (fitsBounds(w, h)) addCandidate(`!${w},${h}`, 'resized');
      }
      if (!candidates.length) throw new IIIFError('E9');
      return { candidates };
    }

    const scale = Math.min(1, TARGET_LONG_EDGE / Math.max(width, height), maxW / width, maxH / height,
      Math.sqrt(maxArea / (width * height)));

    const availableSizes = sizes
      .filter((s) => positive(s?.width) && positive(s?.height) && fitsBounds(s.width, s.height))
      .sort((a, b) => Math.max(a.width, a.height) - Math.max(b.width, b.height));
    const bestListedSize = availableSizes.at(-1) || null;

    const addListedSizeCandidates = (entry) => {
      if (!entry) return;
      if (version === 2) {
        const aspectPreserving = Math.abs(entry.width * height - entry.height * width) <= Math.max(width, height);
        if (aspectPreserving) addCandidate(`${entry.width},`, 'listed-size', entry);
        addCandidate(`${entry.width},${entry.height}`, 'listed-size', entry);
      } else {
        const listedParam = infoHasDims && entry.width === width && entry.height === height
          ? fullSize
          : `${entry.width},${entry.height}`;
        addCandidate(listedParam, 'listed-size', entry);
      }
    };

    // Only emit full/max when info.json confirmed true original dimensions are within bounds
    if (infoHasDims && scale === 1 && fitsBounds(width, height)) {
      addCandidate(fullSize, 'full-within-limit', { width, height });
      addListedSizeCandidates(bestListedSize);
    } else {
      let reqW = Math.max(1, Math.floor(width * scale));
      while (reqW > 1 && !fitsBounds(reqW, Math.ceil(reqW * height / width))) reqW--;
      const validW = fitsBounds(reqW, Math.ceil(reqW * height / width));

      let reqH = Math.max(1, Math.floor(height * scale));
      while (reqH > 1 && !fitsBounds(Math.ceil(reqH * width / height), reqH)) reqH--;
      const validH = fitsBounds(Math.ceil(reqH * width / height), reqH);

      let whW = Math.max(1, Math.floor(width * scale));
      let whH = Math.max(1, Math.floor(height * scale));
      while ((whW > 1 || whH > 1) && !fitsBounds(whW, whH)) {
        if (whW >= whH && whW > 1) whW--;
        else if (whH > 1) whH--;
        else break;
      }
      const validWh = fitsBounds(whW, whH);

      if (canSizeByW && validW) addCandidate(`${reqW},`, 'resized');
      if (canSizeByH && validH) addCandidate(`,${reqH}`, 'resized');
      if (canSizeByConfinedWh && validWh) addCandidate(`!${whW},${whH}`, 'resized');
      if (canSizeByWh && validWh) addCandidate(`${whW},${whH}`, 'resized');
      addListedSizeCandidates(bestListedSize);
    }

    if (!candidates.length) throw new IIIFError('E6');
    return { candidates };
  }

  async function fetchImage(url, signal) {
    const { blob, type } = await fetchResponse(url, signal, 'image/*');
    if (type && !type.startsWith('image/') && !type.startsWith('application/octet-stream')) throw new IIIFError('E6');
    return blob;
  }

  async function loadServiceImage(canvas, signal, resource = null) {
    if (!canvas.serviceId) {
      if (canvas.directImageUrl) {
        return { blob: await fetchImage(canvas.directImageUrl, signal), method: 'direct', size: null };
      }
      throw new IIIFError('E7');
    }
    let infoErr = null;
    if (!resource) {
      try {
        const info = await readResource(servicePath(canvas.serviceId, 'info.json'), signal);
        if (!isImageInfo(info.data)) throw new IIIFError('E6');
        resource = info;
      } catch (err) {
        checkAbort(signal);
        if (err?.code === 'E8') throw err;
        infoErr = err;
      }
    }
    let plan;
    try {
      plan = imagePlan(resource?.data || {}, canvas, resource?.url || canvas.serviceId);
    } catch (err) {
      throw infoErr || err;
    }
    let lastError = null;
    for (const candidate of plan.candidates) {
      try {
        const blob = await fetchImage(candidate.url, signal);
        return { blob, method: candidate.mode, size: candidate.size };
      } catch (err) {
        checkAbort(signal);
        if (err?.code === 'E8') throw err;
        lastError = err;
      }
    }
    throw lastError || infoErr || new IIIFError('E6');
  }

  function formatSourceLabel(prefix, result) {
    if (result.method === 'direct') return `${prefix}（画像 URL 直接取得）`;
    if (result.method === 'full-within-limit') return `${prefix}（原寸取得・${TARGET_LONG_EDGE}px 以下）`;
    if (result.method === 'listed-size' && result.size) {
      return `${prefix}（公表サイズ ${result.size.width}×${result.size.height}px 取得）`;
    }
    return `${prefix}（長辺 ${TARGET_LONG_EDGE}px 上限指定取得）`;
  }

  function syncUrlField() {
    const hasValue = input.value.length > 0;
    field.classList.toggle('has-value', hasValue);
    clearBtn.hidden = !hasValue;
  }

  function clearError() {
    errorBox.hidden = true;
    errorText.textContent = '';
    input.setAttribute('aria-invalid', 'false');
    input.removeAttribute('aria-errormessage');
  }

  function showError(err, failedPageIndex) {
    const message = err instanceof IIIFError ? err.message : ERRORS.E4;
    const isPageError = failedPageIndex !== undefined;
    errorText.textContent = isPageError ? `第 ${failedPageIndex + 1} 頁の画像取得に失敗しました。${message}` : message;
    if (window.KuzushijiImageIngress.hasImage?.()) errorText.textContent += ' 前の画像を維持しています。';
    if (!isPageError) {
      input.setAttribute('aria-invalid', 'true');
      input.setAttribute('aria-errormessage', 'iiifError');
    }
    errorBox.hidden = false;
  }

  function setStatus(text = '') {
    cancelBtn.hidden = !text;
    form.setAttribute('aria-busy', String(Boolean(text)));
    loadBtn.disabled = Boolean(text);
    statusText.textContent = text;
    status.hidden = !text;
  }

  function restorePager() {
    if (!manifest) return;
    pageIndex = displayedIndex ?? 0;
    updatePager();
    if (currentButton) scrollCanvasButtonIntoList(currentButton);
  }

  function cancelRequest(restore = true) {
    activeRequest?.controller.abort();
    activeRequest = null;
    if (restore) restorePager();
    setStatus();
  }

  window.addEventListener('pagehide', () => cancelRequest());
  window.addEventListener('pageshow', () => {
    const sync = () => {
      syncUrlField();
      if (manifest) updatePager();
    };
    sync();
    window.setTimeout(sync, 0);
  });
  window.addEventListener('kuzushiji:localrequest', () => cancelRequest());
  cancelBtn.addEventListener('click', () => {
    cancelRequest();
    input.focus();
  });
  byId('dismissIiifError').addEventListener('click', () => {
    clearError();
    input.focus();
  });

  function isCurrent(request) {
    return activeRequest?.id === request.id && !request.signal.aborted;
  }

  /** @param {string} text @param {(request: ImageRequest) => Promise<void>} task */
  async function withRequest(text, task) {
    cancelRequest(false);
    clearError();
    const controller = new AbortController();
    /** @type {ImageRequest} */
    const request = { id: ++requestId, controller, signal: controller.signal };
    activeRequest = request;
    setStatus(text);
    try {
      await task(request);
    } catch (err) {
      if (isCurrent(request)) {
        restorePager();
        showError(err, request.page);
      }
    } finally {
      if (isCurrent(request)) {
        activeRequest = null;
        setStatus();
      }
    }
  }

  function span(className, text) {
    const node = document.createElement('span');
    node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function renderCanvasList() {
    const fragment = document.createDocumentFragment();
    canvasButtons = manifest.canvases.map((canvas) => {
      const item = document.createElement('div');
      item.className = 'iiif-canvas-item';
      item.setAttribute('role', 'listitem');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'iiif-canvas-btn';
      btn.dataset.canvasIndex = canvas.index;
      btn.tabIndex = canvas.index === 0 ? 0 : -1;
      const thumb = span('iiif-thumb-box');
      thumb.setAttribute('aria-hidden', 'true');
      thumb.append(span('iiif-thumb-fallback', '頁'));
      if (canvas.thumbUrl && (window.location.protocol !== 'https:' || canvas.thumbUrl.protocol === 'https:')) {
        const img = document.createElement('img');
        img.className = 'iiif-thumb-img';
        img.alt = '';
        img.loading = 'lazy';
        img.decoding = 'async';
        img.referrerPolicy = 'no-referrer';
        img.crossOrigin = 'anonymous';
        img.addEventListener('error', () => { img.hidden = true; }, { once: true });
        img.src = canvas.thumbUrl.href;
        thumb.append(img);
      }
      btn.append(thumb, span('iiif-canvas-num', `${canvas.index + 1} 頁`), span('iiif-canvas-caption', canvas.label));
      item.append(btn);
      fragment.append(item);
      return btn;
    });
    canvasList.replaceChildren(fragment);
    canvasList.scrollTop = 0;
  }

  function syncRovingTabIndex(targetIndex) {
    const activeIdx = canvasButtons.length
      ? Math.min(canvasButtons.length - 1, Math.max(0, targetIndex))
      : -1;
    canvasButtons.forEach((btn, idx) => {
      btn.tabIndex = idx === activeIdx ? 0 : -1;
    });
  }

  function markCurrent(index) {
    currentButton?.removeAttribute('aria-current');
    currentButton = canvasButtons[index] || null;
    currentButton?.setAttribute('aria-current', 'true');
    if (!canvasList.contains(document.activeElement) && canvasButtons[index]) {
      syncRovingTabIndex(index);
    }
  }

  function updatePager() {
    const total = manifest.canvases.length;
    pageInput.value = pageIndex + 1;
    pageInput.max = total;
    pageTotal.textContent = `/ ${total}`;
    prevBtn.disabled = pageIndex === 0;
    nextBtn.disabled = pageIndex === total - 1;
  }

  function setManifest(next) {
    manifest = next;
    displayedIndex = null;
    markCurrent();
    rail.dataset.iiifManifest = next ? 'open' : 'closed';
    panel.hidden = !next;
    emptyHint.hidden = Boolean(next);
    if (!next) {
      canvasButtons = [];
      canvasList.replaceChildren();
      return;
    }
    pageIndex = 0;
    manifestLabel.textContent = next.label;
    manifestLabel.title = next.label;
    manifestMeta.textContent = `IIIF v${next.version} ・ 全 ${next.canvases.length} 頁`;
    renderCanvasList();
    updatePager();
  }

  async function applyImage(blob, meta, request) {
    if (!isCurrent(request)) return false;
    setStatus(window.KuzushijiImageIngress.isBusy() ? '先行する処理の完了を待っています…' : '画像を読み込んでいます…');
    const result = await window.KuzushijiImageIngress.loadBlob(blob, { kind: 'iiif', ...meta, signal: request.signal });
    if (isCurrent(request) && result?.superseded) restorePager();
    if (isCurrent(request) && result?.failed) {
      const error = new IIIFError('E6');
      if (result.message) error.message = `${meta.title}：${result.message}`;
      throw error;
    }
  }

  async function loadPage(index, request) {
    const book = manifest;
    const canvas = book.canvases[index];
    request.page = index;
    const result = await loadServiceImage(canvas, request.signal);
    await applyImage(result.blob, {
      title: `${book.label}（${index + 1} / ${book.canvases.length} 頁・${canvas.label}）`,
      source: formatSourceLabel(`IIIF v${book.version}`, result),
    }, request);
  }

  function scrollCanvasButtonIntoList(btn) {
    if (!btn || !canvasList) return;
    const listRect = canvasList.getBoundingClientRect();
    const btnRect = btn.getBoundingClientRect();
    if (listRect.height <= 0 || btnRect.height <= 0) return;
    if (btnRect.top < listRect.top) {
      canvasList.scrollTop += btnRect.top - listRect.top;
    } else if (btnRect.bottom > listRect.bottom) {
      canvasList.scrollTop += btnRect.bottom - listRect.bottom;
    }
  }

  function selectPage(index, moveFocus = false) {
    if (!manifest) return;
    const target = Math.min(manifest.canvases.length - 1, Math.max(0, index));
    return withRequest(`第 ${target + 1} 頁の画像を取得中…`, (request) => {
      pageIndex = target;
      updatePager();
      syncRovingTabIndex(target);
      const btn = canvasButtons[target];
      if (moveFocus) btn.focus({ preventScroll: true });
      scrollCanvasButtonIntoList(btn);
      return loadPage(target, request);
    });
  }

  function urlName(url) {
    const name = url.pathname.split('/').filter(Boolean).at(-1) || url.hostname;
    try {
      return decodeURIComponent(name);
    } catch {
      return name;
    }
  }

  function submitUrl() {
    return withRequest('資料情報を確認中…', async (request) => {
      const url = validateUrl(input.value);
      const resource = await resolveResource(url, request.signal);
      if (!isCurrent(request)) return;
      if (resource.blob) {
        await applyImage(resource.blob, {
          title: urlName(resource.url), source: `画像 URL 直接取得（${resource.url.host}）`,
        }, request);
        return;
      }
      const book = parseManifest(resource.data, resource.url);
      if (book) {
        setManifest(book);
        setStatus(`画像を最適化取得中（長辺 ${TARGET_LONG_EDGE}px）…`);
        await loadPage(0, request);
        return;
      }
      if (!isImageInfo(resource.data)) throw new IIIFError('E6');
      setStatus(`画像を最適化取得中（長辺 ${TARGET_LONG_EDGE}px）…`);
      const serviceId = serviceUrl(embeddedUrl(identifier(resource.data), resource.url) || resource.url);
      const result = await loadServiceImage({ serviceId }, request.signal, resource);
      await applyImage(result.blob, {
        title: extractLabel(resource.data.label, urlName(serviceId)),
        source: formatSourceLabel('IIIF Image API', result),
      }, request);
    });
  }

  function editUrl() {
    cancelRequest();
    syncUrlField();
    clearError();
  }

  input.addEventListener('input', editUrl);
  clearBtn.addEventListener('click', () => {
    input.value = '';
    editUrl();
    input.focus();
  });
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    submitUrl();
  });
  for (const btn of emptyHint.querySelectorAll('[data-iiif-preset]')) {
    btn.addEventListener('click', () => {
      input.value = btn.dataset.iiifPreset;
      syncUrlField();
      input.focus();
      submitUrl();
    });
  }
  closeBtn.addEventListener('click', () => {
    cancelRequest(false);
    clearError();
    setManifest(null);
    input.focus();
  });
  prevBtn.addEventListener('click', () => selectPage(pageIndex - 1));
  nextBtn.addEventListener('click', () => selectPage(pageIndex + 1));

  function jump() {
    if (!manifest) return;
    const number = pageInput.valueAsNumber;
    if (!Number.isFinite(number)) {
      updatePager();
      return;
    }
    const index = Math.min(manifest.canvases.length, Math.max(1, Math.trunc(number))) - 1;
    if (index === pageIndex && (activeRequest?.page === index || currentButton === canvasButtons[index])) {
      updatePager();
    } else {
      selectPage(index);
    }
  }
  pageInput.addEventListener('change', jump);
  pageInput.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    jump();
  });
  canvasList.addEventListener('click', (event) => {
    const btn = event.target.closest('.iiif-canvas-btn');
    if (btn) selectPage(Number(btn.dataset.canvasIndex));
  });
  canvasList.addEventListener('keydown', (event) => {
    const btn = event.target.closest('.iiif-canvas-btn');
    if (!btn || !manifest) return;
    let index = Number(btn.dataset.canvasIndex);
    switch (event.key) {
      case 'ArrowUp': case 'ArrowLeft': index--; break;
      case 'ArrowDown': case 'ArrowRight': index++; break;
      case 'Home': index = 0; break;
      case 'End': index = manifest.canvases.length - 1; break;
      default: return;
    }
    event.preventDefault();
    selectPage(index, true);
  });
  window.addEventListener('kuzushiji:sourcechange', (event) => {
    if (event.detail.kind === 'iiif') {
      if (activeRequest) {
        if (activeRequest.page !== undefined) {
          displayedIndex = activeRequest.page;
          markCurrent(activeRequest.page);
        } else setManifest(null);
        setStatus('文字検出・読み順推定を実行中…（URL を消しても推論は続きます）');
        cancelBtn.hidden = true;
      }
      return;
    }
    if (!activeRequest) clearError();
    displayedIndex = null;
    markCurrent();
  });
  if (typeof ResizeObserver === 'function') {
    let lastListH = 0;
    new ResizeObserver(() => {
      const h = canvasList.clientHeight;
      if (h > 0 && h !== lastListH) {
        lastListH = h;
        if (manifest && currentButton) {
          scrollCanvasButtonIntoList(currentButton);
        }
      }
    }).observe(canvasList);
  }
  syncUrlField();
})();
