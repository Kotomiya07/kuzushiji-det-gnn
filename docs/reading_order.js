/**
 * kuzushiji-det-gnn Reading-Order Pipeline (JS Glue)
 *
 * Shared module used both by the browser demo (`demo-site/app.js`) and by
 * Node.js numerical verification against PyTorch `KuzushijiDetGNN.predict`.
 *
 * Implements exact equivalents of:
 *   - torchvision.ops.roi_align(output_size=(3, 3), spatial_scale=0.25, aligned=True, sampling_ratio=-1)
 *   - models/char_gnn.py: build_knn_graph_gpu, sincos_box_encoding, _branchless_char_scale
 *   - models/decoder.py: decode_char_chains, decode_column_order_beam (BigInt bitmask for M > 31)
 *   - models/col_transformer.py: column bbox construction, col_geo, _compute_col_pair_features, trans_keep_mask
 *
 * IMPORTANT: All boxes passed into reading-order functions MUST be in the
 * resized (long_side=1536, pre-padding) coordinate space with imgW=newW, imgH=newH.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.KuzushijiReadingOrder = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const NUM_FREQS = 8;
  const SIN_COS_FREQS = new Float64Array(NUM_FREQS);
  for (let f = 0; f < NUM_FREQS; f++) {
    SIN_COS_FREQS[f] = Math.pow(2.0, f) * Math.PI;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Exact equivalent of models/char_gnn.py:sincos_box_encoding(norm_boxes, num_freqs=8)
   * Writes 64 float32 values at out[offset .. offset+63]:
   *   for each d in 0..3: [sin(b[d]*2^0*pi)..sin(b[d]*2^7*pi), cos(b[d]*2^0*pi)..cos(b[d]*2^7*pi)]
   */
  function writeSinCosBoxEncoding(b0, b1, b2, b3, out, offset) {
    const vals = [b0, b1, b2, b3];
    let p = offset;
    for (let d = 0; d < 4; d++) {
      const v = vals[d];
      for (let f = 0; f < NUM_FREQS; f++) {
        out[p + f] = Math.sin(v * SIN_COS_FREQS[f]);
        out[p + NUM_FREQS + f] = Math.cos(v * SIN_COS_FREQS[f]);
      }
      p += 16;
    }
  }

  /**
   * Exact equivalent of torchvision.ops.roi_align(feat, rois, output_size=(3,3), spatial_scale=0.25, aligned=True)
   * with default sampling_ratio = -1 (adaptive ceil(bin_size)).
   *
   * @param {Float32Array} featData - [1, C, featH, featW] in NCHW layout
   * @param {number} channels - C (256)
   * @param {number} featH - H/4
   * @param {number} featW - W/4
   * @param {Array<{rx:number, ry:number, rw:number, rh:number}>} boxesResized - length N, resized-space xywh
   * @param {number} [outputSize=3]
   * @param {number} [spatialScale=0.25]
   * @returns {Float32Array} shape [N, C * outputSize * outputSize] (C * 9 = 2304 per box)
   */
  function roiAlign(featData, channels, featH, featW, boxesResized, outputSize = 3, spatialScale = 0.25) {
    const n = boxesResized.length;
    const spatialOut = outputSize * outputSize;
    const perBoxDim = channels * spatialOut;
    const out = new Float32Array(n * perBoxDim);
    if (n === 0) return out;

    const planeStride = featH * featW;

    // Reusable per-bin sample tables (grown dynamically if a huge box has many samples)
    let cap = 256;
    let sI00 = new Int32Array(cap);
    let sI01 = new Int32Array(cap);
    let sI10 = new Int32Array(cap);
    let sI11 = new Int32Array(cap);
    let sW00 = new Float32Array(cap);
    let sW01 = new Float32Array(cap);
    let sW10 = new Float32Array(cap);
    let sW11 = new Float32Array(cap);
    let sValid = new Uint8Array(cap);

    const binStart = new Int32Array(spatialOut);
    const binCount = new Int32Array(spatialOut);
    const binInvCount = new Float32Array(spatialOut);

    for (let i = 0; i < n; i++) {
      const b = boxesResized[i];
      const x1 = b.rx;
      const y1 = b.ry;
      const x2 = x1 + (b.rw > 1.0 ? b.rw : 1.0);
      const y2 = y1 + (b.rh > 1.0 ? b.rh : 1.0);

      // aligned=True: NO clamping of roiWidth/roiHeight to 1.0 (matches torchvision C++ kernel)
      const roiStartW = x1 * spatialScale - 0.5;
      const roiStartH = y1 * spatialScale - 0.5;
      const roiEndW = x2 * spatialScale - 0.5;
      const roiEndH = y2 * spatialScale - 0.5;

      const roiW = roiEndW - roiStartW;
      const roiH = roiEndH - roiStartH;
      const binSizeH = roiH / outputSize;
      const binSizeW = roiW / outputSize;

      const gridH = Math.ceil(binSizeH);
      const gridW = Math.ceil(binSizeW);
      const countPerBin = Math.max(gridH * gridW, 1);
      const totalSamples = spatialOut * countPerBin;

      if (totalSamples > cap) {
        cap = Math.max(totalSamples, cap * 2);
        sI00 = new Int32Array(cap);
        sI01 = new Int32Array(cap);
        sI10 = new Int32Array(cap);
        sI11 = new Int32Array(cap);
        sW00 = new Float32Array(cap);
        sW01 = new Float32Array(cap);
        sW10 = new Float32Array(cap);
        sW11 = new Float32Array(cap);
        sValid = new Uint8Array(cap);
      }

      // Precompute bilinear indices & weights for all 9 bins once, then reuse across all 256 channels
      let cursor = 0;
      for (let ph = 0; ph < outputSize; ph++) {
        for (let pw = 0; pw < outputSize; pw++) {
          const binIdx = ph * outputSize + pw;
          binStart[binIdx] = cursor;
          binCount[binIdx] = countPerBin;
          binInvCount[binIdx] = 1.0 / countPerBin;

          for (let iy = 0; iy < gridH; iy++) {
            const yy = roiStartH + ph * binSizeH + ((iy + 0.5) * binSizeH) / gridH;
            for (let ix = 0; ix < gridW; ix++) {
              const xx = roiStartW + pw * binSizeW + ((ix + 0.5) * binSizeW) / gridW;

              if (yy < -1.0 || yy > featH || xx < -1.0 || xx > featW) {
                sValid[cursor] = 0;
              } else {
                let y = yy <= 0.0 ? 0.0 : yy;
                let x = xx <= 0.0 ? 0.0 : xx;
                let yLow = Math.floor(y);
                let xLow = Math.floor(x);
                let yHigh;
                let xHigh;

                if (yLow >= featH - 1) {
                  yHigh = featH - 1;
                  yLow = featH - 1;
                  y = yLow;
                } else {
                  yHigh = yLow + 1;
                }

                if (xLow >= featW - 1) {
                  xHigh = featW - 1;
                  xLow = featW - 1;
                  x = xLow;
                } else {
                  xHigh = xLow + 1;
                }

                const ly = y - yLow;
                const lx = x - xLow;
                const hy = 1.0 - ly;
                const hx = 1.0 - lx;

                const rowLow = yLow * featW;
                const rowHigh = yHigh * featW;

                sValid[cursor] = 1;
                sI00[cursor] = rowLow + xLow;
                sI01[cursor] = rowLow + xHigh;
                sI10[cursor] = rowHigh + xLow;
                sI11[cursor] = rowHigh + xHigh;
                sW00[cursor] = hy * hx;
                sW01[cursor] = hy * lx;
                sW10[cursor] = ly * hx;
                sW11[cursor] = ly * lx;
              }
              cursor++;
            }
          }
        }
      }

      // Channel-outer loop: cache-friendly contiguous local access on each channel plane
      const boxOutBase = i * perBoxDim;
      for (let c = 0; c < channels; c++) {
        const cOff = c * planeStride;
        const dstBase = boxOutBase + c * spatialOut;
        for (let binIdx = 0; binIdx < spatialOut; binIdx++) {
          let sum = 0.0;
          const start = binStart[binIdx];
          const end = start + binCount[binIdx];
          for (let s = start; s < end; s++) {
            if (sValid[s]) {
              sum +=
                sW00[s] * featData[cOff + sI00[s]] +
                sW01[s] * featData[cOff + sI01[s]] +
                sW10[s] * featData[cOff + sI10[s]] +
                sW11[s] * featData[cOff + sI11[s]];
            }
          }
          out[dstBase + binIdx] = sum * binInvCount[binIdx];
        }
      }
    }

    return out;
  }

  /**
   * Exact equivalent of models/char_gnn.py: build_knn_graph_gpu + pos_enc + rel_size.
   * Assumes n >= 2 (N <= 1 is short-circuited before Stage 2).
   *
   * @param {Array<{rx:number, ry:number, rw:number, rh:number}>} boxesResized
   * @param {number} imgW - resized width (newW, before 32-multiple padding)
   * @param {number} imgH - resized height (newH, before 32-multiple padding)
   * @param {number} [k=12]
   */
  function buildCharGraphAndGeo(boxesResized, imgW, imgH, k = 12) {
    const n = boxesResized.length;
    const wImg = imgW > 1.0 ? imgW : 1.0;
    const hImg = imgH > 1.0 ? imgH : 1.0;

    const x1 = new Float32Array(n);
    const y1 = new Float32Array(n);
    const bw = new Float32Array(n);
    const bh = new Float32Array(n);
    const rawW = new Float32Array(n);
    const rawH = new Float32Array(n);
    const cx = new Float32Array(n);
    const cy = new Float32Array(n);
    const px = new Float32Array(n);
    const py = new Float32Array(n);

    let sumW = 0.0;
    let sumH = 0.0;
    for (let i = 0; i < n; i++) {
      const b = boxesResized[i];
      x1[i] = b.rx;
      y1[i] = b.ry;
      rawW[i] = b.rw;
      rawH[i] = b.rh;
      const wi = b.rw > 1.0 ? b.rw : 1.0;
      const hi = b.rh > 1.0 ? b.rh : 1.0;
      bw[i] = wi;
      bh[i] = hi;
      sumW += wi;
      sumH += hi;
      const cxi = b.rx + b.rw * 0.5;
      const cyi = b.ry + b.rh * 0.5;
      cx[i] = cxi;
      cy[i] = cyi;
      px[i] = cxi / wImg;
      py[i] = cyi / hImg;
    }

    // _branchless_char_scale(char_med_size=None) uses arithmetic MEAN of clamped w/h
    const medW = Math.max(1.0, sumW / Math.max(1, n));
    const medH = Math.max(1.0, sumH / Math.max(1, n));

    // node_geo [N, 67] = [pos_enc(64), rel_size(3)]
    const nodeGeo = new Float32Array(n * 67);
    for (let i = 0; i < n; i++) {
      const base = i * 67;
      writeSinCosBoxEncoding(cx[i] / wImg, cy[i] / hImg, rawW[i] / wImg, rawH[i] / hImg, nodeGeo, base);
      nodeGeo[base + 64] = clamp(bw[i] / medW, 0.1, 5.0);
      nodeGeo[base + 65] = clamp(bh[i] / medH, 0.1, 5.0);
      nodeGeo[base + 66] = clamp(bh[i] / bw[i], 0.1, 10.0);
    }

    // k-NN graph: [N, k]
    const knnIdx = new Int32Array(n * k);
    const knnValidF = new Float32Array(n * k);
    const edgeAttr = new Float32Array(n * k * 10);

    const kEff = Math.min(k, Math.max(1, n - 1));
    const topD = new Float64Array(kEff);
    const topI = new Int32Array(kEff);

    for (let i = 0; i < n; i++) {
      const pxi = px[i];
      const pyi = py[i];

      // Initialize top-kEff with +Infinity
      for (let t = 0; t < kEff; t++) {
        topD[t] = 1e6;
        topI[t] = 0;
      }

      // Insertion into sorted top-kEff ascending by Euclidean distance in normalized (px, py)
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const ddx = px[j] - pxi;
        const ddy = py[j] - pyi;
        const d = Math.sqrt(ddx * ddx + ddy * ddy);
        if (d < topD[kEff - 1]) {
          let pos = kEff - 1;
          while (pos > 0 && d < topD[pos - 1]) {
            topD[pos] = topD[pos - 1];
            topI[pos] = topI[pos - 1];
            pos--;
          }
          topD[pos] = d;
          topI[pos] = j;
        }
      }

      const sx1 = x1[i];
      const sy1 = y1[i];
      const sw = bw[i];
      const sh = bh[i];
      const scx = cx[i];
      const scy = cy[i];
      const sx2 = sx1 + sw;
      const sy2 = sy1 + sh;

      const rowK = i * k;
      for (let t = 0; t < k; t++) {
        const isValid = t < kEff && topD[t] < 1e5;
        const slot = rowK + t;
        if (!isValid) {
          knnIdx[slot] = 0;
          knnValidF[slot] = 0.0;
          continue;
        }
        const nb = topI[t];
        knnIdx[slot] = nb;
        knnValidF[slot] = 1.0;

        const nx1 = x1[nb];
        const ny1 = y1[nb];
        const nw = bw[nb];
        const nh = bh[nb];
        const ncx = cx[nb];
        const ncy = cy[nb];
        const nx2 = nx1 + nw;
        const ny2 = ny1 + nh;

        const dx = (ncx - scx) / medW;
        const dy = (ncy - scy) / medH;
        const euclid = Math.sqrt(dx * dx + dy * dy + 1e-6);
        const sinT = dy / euclid;
        const cosT = dx / euclid;
        const logWr = Math.log(nw / sw);
        const logHr = Math.log(nh / sh);

        const ix1 = sx1 > nx1 ? sx1 : nx1;
        const ix2 = sx2 < nx2 ? sx2 : nx2;
        const iy1 = sy1 > ny1 ? sy1 : ny1;
        const iy2 = sy2 < ny2 ? sy2 : ny2;

        const iw = ix2 > ix1 ? ix2 - ix1 : 0.0;
        const ih = iy2 > iy1 ? iy2 - iy1 : 0.0;
        const ux = Math.max(1e-4, (sx2 > nx2 ? sx2 : nx2) - (sx1 < nx1 ? sx1 : nx1));
        const uy = Math.max(1e-4, (sy2 > ny2 ? sy2 : ny2) - (sy1 < ny1 ? sy1 : ny1));
        const xIou = iw / ux;
        const yIou = ih / uy;
        const inter = iw * ih;
        const union = Math.max(1e-4, sw * sh + nw * nh - inter);
        const boxIou = inter / union;

        const eBase = slot * 10;
        edgeAttr[eBase + 0] = clamp(dx, -10.0, 10.0);
        edgeAttr[eBase + 1] = clamp(dy, -10.0, 10.0);
        edgeAttr[eBase + 2] = clamp(euclid, 0.0, 15.0);
        edgeAttr[eBase + 3] = sinT;
        edgeAttr[eBase + 4] = cosT;
        edgeAttr[eBase + 5] = clamp(logWr, -3.0, 3.0);
        edgeAttr[eBase + 6] = clamp(logHr, -3.0, 3.0);
        edgeAttr[eBase + 7] = xIou;
        edgeAttr[eBase + 8] = yIou;
        edgeAttr[eBase + 9] = boxIou;
      }
    }

    return { knnIdx, knnValidF, edgeAttr, nodeGeo };
  }

  /**
   * Exact equivalent of models/decoder.py:decode_char_chains
   *
   * @param {Float32Array} nextLogits - [N, k + 1]
   * @param {Int32Array} knnIdx - [N, k]
   * @param {Float32Array} knnValidF - [N, k]
   * @param {number} nValid
   * @param {number} [k=12]
   * @param {number} [minLinkProb=0.25]
   * @returns {number[][]} chains (list of char index arrays)
   */
  function decodeCharChains(nextLogits, knnIdx, knnValidF, nValid, k = 12, minLinkProb = 0.25) {
    if (nValid === 0) return [];
    if (nValid === 1) return [[0]];

    const stride = k + 1;
    const probs = new Float64Array(stride);
    const candidates = [];

    for (let u = 0; u < nValid; u++) {
      const row = u * stride;
      let maxV = -Infinity;
      for (let j = 0; j < stride; j++) {
        const v = nextLogits[row + j];
        if (v > maxV) maxV = v;
      }
      let sumExp = 0.0;
      for (let j = 0; j < stride; j++) {
        const e = Math.exp(nextLogits[row + j] - maxV);
        probs[j] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      for (let j = 0; j < stride; j++) {
        probs[j] *= invSum;
      }

      const eocP = probs[k];
      const kRow = u * k;
      for (let j = 0; j < k; j++) {
        if (knnValidF[kRow + j] < 0.5) continue;
        const v = knnIdx[kRow + j];
        if (v >= nValid || v === u) continue;
        const p = probs[j];
        if (p >= minLinkProb && p > eocP) {
          candidates.push({ p, u, v });
        }
      }
    }

    // Python's list.sort(key=lambda x: x[0], reverse=True) is stable
    candidates.sort((a, b) => b.p - a.p);

    const nextOf = new Int32Array(nValid).fill(-1);
    const prevOf = new Int32Array(nValid).fill(-1);

    for (let i = 0; i < candidates.length; i++) {
      const { u, v } = candidates[i];
      if (nextOf[u] !== -1 || prevOf[v] !== -1) continue;
      let hu = u;
      while (prevOf[hu] !== -1) {
        hu = prevOf[hu];
      }
      if (hu === v) continue;
      nextOf[u] = v;
      prevOf[v] = u;
    }

    const chains = [];
    const visited = new Uint8Array(nValid);
    for (let u = 0; u < nValid; u++) {
      if (prevOf[u] === -1 && !visited[u]) {
        const chain = [];
        let cur = u;
        while (cur !== -1 && !visited[cur]) {
          visited[cur] = 1;
          chain.push(cur);
          cur = nextOf[cur];
        }
        chains.push(chain);
      }
    }

    return chains;
  }

  /**
   * Build all Stage-3 (ColumnPooling + ColumnOrderTransformer) non-neural geometric inputs in JS.
   * Assumes m = chains.length >= 2 (M <= 1 is short-circuited before Stage 3).
   *
   * Matches models/full_model.py:188-201 and models/col_transformer.py:54-92, 187-222, 272-278.
   */
  function buildColumnInputs(chains, boxesResized, imgW, imgH) {
    const n = boxesResized.length;
    const m = chains.length;
    const wImg = imgW > 1.0 ? imgW : 1.0;
    const hImg = imgH > 1.0 ? imgH : 1.0;

    const memberMaskF = new Float32Array(m * n);
    const colStartIdx = new Int32Array(m);
    const colEndIdx = new Int32Array(m);
    const colBboxes = new Float32Array(m * 4);
    const colStartX = new Float32Array(m);
    const colStartY = new Float32Array(m);
    const colEndX = new Float32Array(m);
    const colEndY = new Float32Array(m);
    const colMeanW = new Float32Array(m);
    const colMeanH = new Float32Array(m);
    const colLen = new Float32Array(m);

    let sumMeanW = 0.0;
    let sumMeanH = 0.0;

    for (let c = 0; c < m; c++) {
      const ch = chains[c];
      const len = ch.length;
      const startI = ch[0];
      const endI = ch[len - 1];
      colStartIdx[c] = startI;
      colEndIdx[c] = endI;
      colLen[c] = Math.max(1.0, len);

      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      let sw = 0.0;
      let sh = 0.0;

      const mRow = c * n;
      for (let t = 0; t < len; t++) {
        const ci = ch[t];
        memberMaskF[mRow + ci] = 1.0;
        const b = boxesResized[ci];
        if (b.rx < minX) minX = b.rx;
        if (b.ry < minY) minY = b.ry;
        const bx2 = b.rx + b.rw;
        const by2 = b.ry + b.rh;
        if (bx2 > maxX) maxX = bx2;
        if (by2 > maxY) maxY = by2;
        sw += b.rw > 1.0 ? b.rw : 1.0;
        sh += b.rh > 1.0 ? b.rh : 1.0;
      }

      colBboxes[c * 4 + 0] = minX;
      colBboxes[c * 4 + 1] = minY;
      colBboxes[c * 4 + 2] = Math.max(1.0, maxX - minX);
      colBboxes[c * 4 + 3] = Math.max(1.0, maxY - minY);

      const bs = boxesResized[startI];
      const be = boxesResized[endI];
      colStartX[c] = bs.rx + bs.rw * 0.5;
      colStartY[c] = bs.ry + bs.rh * 0.5;
      colEndX[c] = be.rx + be.rw * 0.5;
      colEndY[c] = be.ry + be.rh * 0.5;

      const mw = sw / colLen[c];
      const mh = sh / colLen[c];
      colMeanW[c] = mw;
      colMeanH[c] = mh;
      sumMeanW += mw;
      sumMeanH += mh;
    }

    // ColumnPooling lines 75-76: arithmetic mean over valid columns
    const pageMedW = Math.max(1.0, sumMeanW / Math.max(1, m));
    const pageMedH = Math.max(1.0, sumMeanH / Math.max(1, m));

    // col_geo [M, 67] = [pos_enc(64), log1p(col_len)(1), rel_mean_w(1), rel_mean_h(1)]
    const colGeo = new Float32Array(m * 67);
    const colCx = new Float32Array(m);
    const colCy = new Float32Array(m);
    const colX1 = new Float32Array(m);
    const colX2 = new Float32Array(m);
    const colY1 = new Float32Array(m);
    const colY2 = new Float32Array(m);

    for (let c = 0; c < m; c++) {
      const bx = colBboxes[c * 4 + 0];
      const by = colBboxes[c * 4 + 1];
      const bw = colBboxes[c * 4 + 2];
      const bh = colBboxes[c * 4 + 3];
      const ccx = bx + bw * 0.5;
      const ccy = by + bh * 0.5;
      colCx[c] = ccx;
      colCy[c] = ccy;
      colX1[c] = bx;
      colX2[c] = bx + Math.max(1.0, bw);
      colY1[c] = by;
      colY2[c] = by + Math.max(1.0, bh);

      const base = c * 67;
      writeSinCosBoxEncoding(ccx / wImg, ccy / hImg, bw / wImg, bh / hImg, colGeo, base);
      colGeo[base + 64] = Math.log1p(colLen[c]);
      colGeo[base + 65] = clamp(colMeanW[c] / pageMedW, 0.1, 5.0);
      colGeo[base + 66] = clamp(colMeanH[c] / pageMedH, 0.1, 5.0);
    }

    // pair_feat [M, M, 8] — direction (i -> j) is j - i!
    // Matches col_transformer.py:_compute_col_pair_features lines 197-222
    const pairFeat = new Float32Array(m * m * 8);
    for (let i = 0; i < m; i++) {
      const iEndX = colEndX[i];
      const iEndY = colEndY[i];
      const iCx = colCx[i];
      const iCy = colCy[i];
      const iX1 = colX1[i];
      const iX2 = colX2[i];
      const iY1 = colY1[i];
      const iY2 = colY2[i];
      const iMw = Math.max(1.0, colMeanW[i]);
      const iMh = Math.max(1.0, colMeanH[i]);

      for (let j = 0; j < m; j++) {
        const dxEs = (colStartX[j] - iEndX) / wImg;
        const dyEs = (colStartY[j] - iEndY) / hImg;
        const dxCc = (colCx[j] - iCx) / wImg;
        const dyCc = (colCy[j] - iCy) / hImg;

        const jX1 = colX1[j];
        const jX2 = colX2[j];
        const jY1 = colY1[j];
        const jY2 = colY2[j];

        const ix = Math.max(0.0, Math.min(iX2, jX2) - Math.max(iX1, jX1));
        const ux = Math.max(1e-4, Math.max(iX2, jX2) - Math.min(iX1, jX1));
        const iy = Math.max(0.0, Math.min(iY2, jY2) - Math.max(iY1, jY1));
        const uy = Math.max(1e-4, Math.max(iY2, jY2) - Math.min(iY1, jY1));
        const xIou = ix / ux;
        const yIou = iy / uy;

        const jMw = Math.max(1.0, colMeanW[j]);
        const jMh = Math.max(1.0, colMeanH[j]);
        const logWr = clamp(Math.log(jMw / iMw), -3.0, 3.0);
        const logHr = clamp(Math.log(jMh / iMh), -3.0, 3.0);

        const base = (i * m + j) * 8;
        pairFeat[base + 0] = dxEs;
        pairFeat[base + 1] = dyEs;
        pairFeat[base + 2] = dxCc;
        pairFeat[base + 3] = dyCc;
        pairFeat[base + 4] = xIou;
        pairFeat[base + 5] = yIou;
        pairFeat[base + 6] = logWr;
        pairFeat[base + 7] = logHr;
      }
    }

    // trans_keep_mask [M+1, M+1]: 1.0 where valid, 0.0 where masked to -1e4
    // Masked entries:
    //   - (0, M): BOS -> EOS forbidden when M >= 1
    //   - (i+1, i) for i = 0..M-1: self-transition col_i -> col_i forbidden
    const mp1 = m + 1;
    const transKeepMask = new Float32Array(mp1 * mp1);
    transKeepMask.fill(1.0);
    transKeepMask[0 * mp1 + m] = 0.0;
    for (let i = 0; i < m; i++) {
      transKeepMask[(i + 1) * mp1 + i] = 0.0;
    }

    return {
      memberMaskF,
      colStartIdx,
      colEndIdx,
      colGeo,
      pairFeat,
      transKeepMask,
      colBboxes,
    };
  }

  /**
   * Numerically stable -logaddexp(0, -x) = log(sigmoid(x))
   */
  function logSigmoid(x) {
    if (x >= 0) {
      return -Math.log1p(Math.exp(-x));
    }
    return x - Math.log1p(Math.exp(x));
  }

  /**
   * Exact equivalent of models/decoder.py:decode_column_order_beam
   * Uses BigInt bitmasks so M > 31 (e.g. 36+ columns on multi-segment/spread pages) never overflows.
   *
   * @param {Float32Array} colTransLogits - [(M+1), (M+1)]
   * @param {Float32Array|null} colOrderA - [M, M]
   * @param {number} mValid - M
   * @param {number} [beamWidth=8]
   * @param {number} [pairWeight=0.25]
   * @returns {number[]} column order permutation of 0..M-1
   */
  function decodeColumnOrderBeam(colTransLogits, colOrderA, mValid, beamWidth = 8, pairWeight = 0.25) {
    if (mValid === 0) return [];
    if (mValid === 1) return [0];

    const mp1 = mValid + 1;
    // Row-wise log_softmax over colTransLogits [M+1, M+1]
    const logProbs = new Float64Array(mp1 * mp1);
    for (let r = 0; r < mp1; r++) {
      const off = r * mp1;
      let maxV = -Infinity;
      for (let c = 0; c < mp1; c++) {
        const v = colTransLogits[off + c];
        if (v > maxV) maxV = v;
      }
      let sumExp = 0.0;
      for (let c = 0; c < mp1; c++) {
        sumExp += Math.exp(colTransLogits[off + c] - maxV);
      }
      const logZ = maxV + Math.log(sumExp);
      for (let c = 0; c < mp1; c++) {
        logProbs[off + c] = colTransLogits[off + c] - logZ;
      }
    }

    let pairLp = null;
    if (colOrderA && pairWeight > 0.0) {
      pairLp = new Float64Array(mValid * mValid);
      for (let i = 0; i < mValid * mValid; i++) {
        pairLp[i] = logSigmoid(colOrderA[i]);
      }
    }

    const colBits = new Array(mValid);
    for (let c = 0; c < mValid; c++) {
      colBits[c] = 1n << BigInt(c);
    }

    let beams = [{ score: 0.0, lastRow: 0, mask: 0n, path: [] }];

    for (let step = 0; step < mValid; step++) {
      const nextBeams = [];
      for (let bi = 0; bi < beams.length; bi++) {
        const { score, lastRow, mask, path } = beams[bi];
        const rowOff = lastRow * mp1;
        const pathLen = path.length;

        const scoredCands = [];
        for (let c = 0; c < mValid; c++) {
          if ((mask & colBits[c]) !== 0n) continue;
          let stepS = logProbs[rowOff + c];
          if (pairLp !== null && pathLen > 0) {
            let pSum = 0.0;
            for (let pi = 0; pi < pathLen; pi++) {
              pSum += pairLp[path[pi] * mValid + c];
            }
            stepS += pairWeight * (pSum / pathLen);
          }
          scoredCands.push({ stepS, c });
        }

        scoredCands.sort((a, b) => b.stepS - a.stepS);
        const topK = scoredCands.length < beamWidth ? scoredCands.length : beamWidth;
        for (let ci = 0; ci < topK; ci++) {
          const { stepS, c } = scoredCands[ci];
          const nextPath = path.slice();
          nextPath.push(c);
          nextBeams.push({
            score: score + stepS,
            lastRow: c + 1,
            mask: mask | colBits[c],
            path: nextPath,
          });
        }
      }

      nextBeams.sort((a, b) => b.score - a.score);
      beams = nextBeams.length > beamWidth ? nextBeams.slice(0, beamWidth) : nextBeams;
    }

    let bestScore = -Infinity;
    let bestPath = null;
    for (let bi = 0; bi < beams.length; bi++) {
      const { score, lastRow, path } = beams[bi];
      const total = score + logProbs[lastRow * mp1 + mValid];
      if (total > bestScore) {
        bestScore = total;
        bestPath = path;
      }
    }

    if (!bestPath) {
      bestPath = [];
      for (let c = 0; c < mValid; c++) bestPath.push(c);
    }
    return bestPath;
  }

  return {
    roiAlign,
    buildCharGraphAndGeo,
    decodeCharChains,
    buildColumnInputs,
    decodeColumnOrderBeam,
  };
});
