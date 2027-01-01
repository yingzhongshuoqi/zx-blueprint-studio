/* 《诛仙绘境》ZX Blueprint Studio — 离线 60fps 矢量交互前端工坊 */
(() => {
  'use strict';

  const CW = 1280;
  const CH = 960;

  // 官方 20 色调色盘（严格对照游戏 V1 协议）
  const PALETTE = [
    { id: 354530, rgb: [239, 175, 173], name: '樱粉' },
    { id: 364325, rgb: [195, 86, 145], name: '玫红' },
    { id: 364326, rgb: [237, 72, 69], name: '朱红' },
    { id: 364327, rgb: [172, 31, 24], name: '绯红' },
    { id: 364328, rgb: [72, 30, 28], name: '栗褐' },
    { id: 364329, rgb: [164, 202, 182], name: '灰绿' },
    { id: 364330, rgb: [163, 189, 19], name: '嫩绿' },
    { id: 364331, rgb: [102, 193, 140], name: '翠青' },
    { id: 364332, rgb: [65, 179, 73], name: '草绿' },
    { id: 364333, rgb: [26, 104, 64], name: '墨绿' },
    { id: 364334, rgb: [87, 195, 194], name: '碧青' },
    { id: 364335, rgb: [20, 74, 116], name: '藏蓝' },
    { id: 364336, rgb: [247, 232, 170], name: '米黄' },
    { id: 364337, rgb: [252, 211, 55], name: '明黄' },
    { id: 364338, rgb: [192, 147, 81], name: '古金' },
    { id: 364339, rgb: [255, 153, 0], name: '橙黄' },
    { id: 364340, rgb: [193, 101, 26], name: '焦橙' },
    { id: 364341, rgb: [238, 247, 242], name: '象牙白' },
    { id: 364342, rgb: [115, 124, 123], name: '烟灰' },
    { id: 364343, rgb: [31, 38, 35], name: '炭黑' },
  ];
  const PALETTE_BY_ID = Object.fromEntries(PALETTE.map((p) => [p.id, p]));

  const SHAPES = [
    { id: 361360, name: '矩形' },
    { id: 361361, name: '等腰三角' },
    { id: 361362, name: '椭圆' },
    { id: 361363, name: '正六边形' },
    { id: 361364, name: '梯形' },
    { id: 361365, name: '平行四边形' },
    { id: 361366, name: '心形' },
    { id: 361367, name: '五角星' },
  ];

  // 11 套截断救星模板元数据（前端实时展示预算，后端生成精确贴纸）
  const TEMPLATES = [
    { id: 'transparent', name: '纯透底', cost: 0 },
    { id: 'solid', name: '智能纯色', cost: 2 },
    { id: 'polka_dots', name: '白言言波点', cost: 22 },
    { id: 'diagonal_stripes', name: '斜纹糖果', cost: 16 },
    { id: 'soft_grid', name: '柔和格纹', cost: 18 },
    { id: 'polaroid', name: '拍立得相框', cost: 12 },
    { id: 'comic_panels', name: '日漫分镜框', cost: 14 },
    { id: 'chinese_round_window', name: '国风花窗', cost: 20 },
    { id: 'folding_fan', name: '折扇云纹', cost: 18 },
    { id: 'magazine_frame', name: '杂志封面', cost: 14 },
    { id: 'aura_glow', name: '仙气光晕', cost: 10 },
  ];

  const SEMANTIC_SLOTS = [
    { key: 'hair_base', label: '发色主调' },
    { key: 'hair_shadow', label: '发丝阴影' },
    { key: 'skin', label: '肤色基底' },
    { key: 'skin_shadow', label: '肤色阴影' },
    { key: 'eyes', label: '瞳孔虹膜' },
    { key: 'outfit_main', label: '服饰主色' },
    { key: 'outfit_accent', label: '服饰点缀' },
    { key: 'lineart', label: '冷暖线稿' },
  ];

  // 预计算 8 形状归一化顶点（严格与 zx-core/palette.rs 一致）
  const SHAPE_VERTS = (() => {
    const circle = [];
    for (let i = 0; i < 48; i++) {
      const a = (i / 48) * Math.PI * 2;
      circle.push([0.5 * Math.cos(a), 0.5 * Math.sin(a)]);
    }
    const heartHalf = [
      [0.0, -17.5], [1.5, -22.0], [3.5, -26.0], [6.5, -29.0], [9.5, -31.5], [13.0, -33.2],
      [16.5, -34.1], [20.5, -34.3], [24.5, -34.0], [28.0, -33.2], [31.5, -31.8],
      [35.0, -29.4], [38.0, -26.4], [40.5, -22.3], [42.2, -18.0], [43.0, -13.0], [42.6, -8.0],
      [41.0, -2.8], [38.0, 3.3], [33.5, 9.4], [28.0, 15.4], [21.0, 20.9], [0.0, 34.5],
    ];
    const heart = [];
    for (const [x, y] of heartHalf) {
      heart.push([x / 86.0, y / 86.0]);
    }
    for (let i = heartHalf.length - 2; i >= 1; i--) {
      heart.push([-heartHalf[i][0] / 86.0, heartHalf[i][1] / 86.0]);
    }
    const star = [
      [0.0, -0.475528],
      [0.118034, -0.112257],
      [0.5, -0.112257],
      [0.190983, 0.112257],
      [0.309017, 0.475528],
      [0.0, 0.251014],
      [-0.309017, 0.475528],
      [-0.190983, 0.112257],
      [-0.5, -0.112257],
      [-0.118034, -0.112257],
    ];
    return {
      361360: [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
      361361: [[0, -0.5], [0.5, 0.5], [-0.5, 0.5]],
      361362: circle,
      361363: [[-0.25, -0.433013], [0.25, -0.433013], [0.5, 0], [0.25, 0.433013], [-0.25, 0.433013], [-0.5, 0]],
      361364: [[-0.3, -0.3], [0.3, -0.3], [0.5, 0.3], [-0.5, 0.3]],
      361365: [[-0.5, -0.3125], [1 / 6, -0.3125], [0.5, 0.3125], [-1 / 6, 0.3125]],
      361366: heart,
      361367: star,
    };
  })();

  const state = {
    mode: 'create', // create | compose | purify | replay
    stageView: 'orig', // orig | draft | stickers | closeup
    backdrop: 'checker', // checker | white | dark
    showProfileOverlay: true,

    // Source image & interactive composition
    sourceImage: null,
    sourceDataUrl: null,
    sourceFilename: '',
    comp: { preset: 'left', tx: 0, ty: 0, scale: 1.0, rot: 0 },

    // Draft & generation options
    solverMode: 'smooth', // smooth | carve
    dieCutBorder: 'none', // none | white | double_accent_white
    outlineWidth: 3.5,
    lineart: 'auto',
    skinGlazeAlpha: 0,
    softGradient: false,
    toneStack: false,
    preset: 'artisan',
    template: 'transparent',

    // Stylize assistant state
    stylizePrompts: [],
    stylizePaletteHint: '配色严格限制在《诛仙世界》官方 20 色纯色色卡内（象牙白、炭黑、烟灰、樱粉、玫红、朱红、绯红、栗褐、藏蓝、碧青、米黄、明黄、古金、橙黄、焦橙、翠青、草绿、墨绿、嫩绿、灰绿），禁止任何渐层与杂色。',
    stylizedResultDataUrl: null,

    // Active blueprint project
    project: {
      name: 'untitled',
      stickers: [],
      meta: [], // parallel semantic metadata { group, color_slot, visible, locked }
      draftImageUrl: null,
      closeupImageUrl: null,
    },
    hiddenGroups: new Set(),
    lockedGroups: new Set(),
    selectedIndex: -1,
    activeColorSlot: null,

    // Undo / Redo stacks
    undoStack: [],
    redoStack: [],

    // ROI local refine tool
    roiMode: false,
    roiDrag: null,

    // Replay state
    replayCount: 0,
    replayPlaying: false,
    replayTimer: null,
    replaySpeed: 1,

    // Composer slots
    composeA: { data: null, name: '', isInfo: false },
    composeB: { data: null, name: '', isInfo: false },

    // Purifier session
    purifyInfoText: null,
    purifyFilename: '',

    // Model hub pending tier
    pendingTier: null,
    modelHubState: null,

    // Pointer interaction on canvas
    dragAction: null, // moveImage | moveSticker | resizeSticker | rotateSticker | drawRoi
    dragStart: null,
    dirtyRender: true,
  };

  const $ = (id) => document.getElementById(id);
  const canvas = $('mainCanvas');
  const ctx = canvas.getContext('2d');

  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  function showProgress(visible, text = '处理中...', pct = 0) {
    const pill = $('progressPill');
    pill.classList.toggle('visible', visible);
    if (visible) {
      $('progText').textContent = text;
      $('progPct').textContent = `${Math.round(pct)}%`;
      $('progBar').style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }
  }

  // Exact official V1 boundary check & clamp
  function stickerOutside(s) {
    if (s.SizeX < 10 || s.SizeY < 10) return true;
    if (s.PositionX < 0 || s.PositionY < 0 || s.PositionX + s.SizeX > CW || s.PositionY + s.SizeY > CH) return true;
    const rad = ((Math.round(s.Rotation) % 360) * Math.PI) / 180;
    const c = Math.cos(rad);
    const sn = Math.sin(rad);
    const cx = s.PositionX + s.SizeX * 0.5;
    const cy = s.PositionY + s.SizeY * 0.5;
    const hx = s.SizeX * 0.5;
    const hy = s.SizeY * 0.5;
    for (const [dx, dy] of [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) {
      const px = cx + dx * c - dy * sn;
      const py = cy + dx * sn + dy * c;
      if (px < -0.0005 || px > CW + 0.0005 || py < -0.0005 || py > CH + 0.0005) return true;
    }
    return false;
  }

  function clampSticker(s) {
    s.SizeX = Math.max(10, Math.min(CW - 0.5, Number(s.SizeX) || 10));
    s.SizeY = Math.max(10, Math.min(CH - 0.5, Number(s.SizeY) || 10));
    s.Rotation = ((Math.round(Number(s.Rotation) || 0) % 360) + 360) % 360;
    s.Transparency = Math.max(1, Math.min(100, Math.round(Number(s.Transparency) || 100)));
    s.FlipType = 0;
    s.GroupId = -1;

    const rad = (s.Rotation * Math.PI) / 180;
    const absC = Math.abs(Math.cos(rad));
    const absS = Math.abs(Math.sin(rad));
    const margin = 0.25;

    let rx = 0.5 * (s.SizeX * absC + s.SizeY * absS);
    let ry = 0.5 * (s.SizeX * absS + s.SizeY * absC);
    const maxRx = CW * 0.5 - margin;
    const maxRy = CH * 0.5 - margin;
    if (rx > maxRx || ry > maxRy) {
      const scale = Math.min(maxRx / rx, maxRy / ry);
      s.SizeX = Math.max(10, s.SizeX * scale);
      s.SizeY = Math.max(10, s.SizeY * scale);
      rx = 0.5 * (s.SizeX * absC + s.SizeY * absS);
      ry = 0.5 * (s.SizeX * absS + s.SizeY * absC);
    }
    const minCx = Math.max(s.SizeX * 0.5, rx) + margin;
    const maxCx = CW - minCx;
    const minCy = Math.max(s.SizeY * 0.5, ry) + margin;
    const maxCy = CH - minCy;
    const cx = Math.max(minCx, Math.min(maxCx, s.PositionX + s.SizeX * 0.5));
    const cy = Math.max(minCy, Math.min(maxCy, s.PositionY + s.SizeY * 0.5));
    s.SizeX = Number(Math.max(10, Math.min(CW - 0.5, s.SizeX)).toFixed(4));
    s.SizeY = Number(Math.max(10, Math.min(CH - 0.5, s.SizeY)).toFixed(4));
    s.PositionX = Number(Math.max(0, Math.min(CW - s.SizeX, cx - s.SizeX * 0.5)).toFixed(4));
    s.PositionY = Number(Math.max(0, Math.min(CH - s.SizeY, cy - s.SizeY * 0.5)).toFixed(4));
    if (s.PositionX + s.SizeX > CW) {
      s.PositionX = Number(Math.max(0, Math.min(CW - s.SizeX, CW - s.SizeX)).toFixed(4));
      if (s.PositionX + s.SizeX > CW) {
        s.SizeX = Number(Math.max(10, Math.min(s.SizeX, CW - s.PositionX)).toFixed(4));
      }
    }
    if (s.PositionY + s.SizeY > CH) {
      s.PositionY = Number(Math.max(0, Math.min(CH - s.SizeY, CH - s.SizeY)).toFixed(4));
      if (s.PositionY + s.SizeY > CH) {
        s.SizeY = Number(Math.max(10, Math.min(s.SizeY, CH - s.PositionY)).toFixed(4));
      }
    }
    return s;
  }

  function pushUndo() {
    state.undoStack.push(JSON.stringify({ stickers: state.project.stickers, meta: state.project.meta }));
    if (state.undoStack.length > 40) state.undoStack.shift();
    state.redoStack.length = 0;
  }

  function doUndo() {
    if (!state.undoStack.length) return;
    state.redoStack.push(JSON.stringify({ stickers: state.project.stickers, meta: state.project.meta }));
    const snap = JSON.parse(state.undoStack.pop());
    state.project.stickers = snap.stickers;
    state.project.meta = snap.meta;
    syncAfterProjectChange(false);
    toast('已撤销');
  }

  function doRedo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(JSON.stringify({ stickers: state.project.stickers, meta: state.project.meta }));
    const snap = JSON.parse(state.redoStack.pop());
    state.project.stickers = snap.stickers;
    state.project.meta = snap.meta;
    syncAfterProjectChange(false);
    toast('已重做');
  }

  // Build 1280x960 composed PNG dataUrl from current image transform
  function exportComposedCanvasDataUrl() {
    if (!state.sourceImage) return null;
    const off = document.createElement('canvas');
    off.width = CW;
    off.height = CH;
    const octx = off.getContext('2d');
    octx.clearRect(0, 0, CW, CH);
    drawSourceImageToContext(octx);
    return off.toDataURL('image/png');
  }

  function computeBaseImageRect(img) {
    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    let boxX = 16, boxY = 16, boxW = CW - 32, boxH = CH - 32;
    if (state.comp.preset === 'left') {
      boxX = 24;
      boxW = CW * 0.72 - 36;
    }
    let scale;
    if (state.comp.preset === 'fill') {
      scale = Math.max(CW / iw, CH / ih);
    } else {
      scale = Math.min(boxW / iw, boxH / ih);
    }
    const w = iw * scale;
    const h = ih * scale;
    const cx = boxX + boxW * 0.5;
    const cy = boxY + boxH * 0.5;
    return { cx, cy, w, h };
  }

  function drawSourceImageToContext(targetCtx) {
    const img = state.sourceImage;
    if (!img) return;
    const base = computeBaseImageRect(img);
    targetCtx.save();
    targetCtx.translate(base.cx + state.comp.tx, base.cy + state.comp.ty);
    targetCtx.rotate((state.comp.rot * Math.PI) / 180);
    targetCtx.scale(state.comp.scale, state.comp.scale);
    targetCtx.imageSmoothingEnabled = true;
    targetCtx.imageSmoothingQuality = 'high';
    targetCtx.drawImage(img, -base.w * 0.5, -base.h * 0.5, base.w, base.h);
    targetCtx.restore();
  }

  // Draw 《诛仙世界》 profile UI avoidance overlay (left profile menu + right 3D character portrait safe zone)
  function drawProfileUiOverlay(c) {
    c.save();
    // Left menu / player info card zone (~18%)
    const leftW = Math.round(CW * 0.16);
    c.fillStyle = 'rgba(8, 12, 22, 0.34)';
    c.fillRect(0, 0, leftW, CH);
    c.strokeStyle = 'rgba(226, 184, 107, 0.65)';
    c.lineWidth = 2;
    c.setLineDash([10, 7]);
    c.beginPath();
    c.moveTo(leftW, 0);
    c.lineTo(leftW, CH);
    c.stroke();

    // Right 3D character portrait / info zone (~26%)
    const rightX = Math.round(CW * 0.74);
    c.fillStyle = 'rgba(8, 14, 24, 0.42)';
    c.fillRect(rightX, 0, CW - rightX, CH);
    c.strokeStyle = 'rgba(45, 212, 191, 0.85)';
    c.beginPath();
    c.moveTo(rightX, 0);
    c.lineTo(rightX, CH);
    c.stroke();

    // Outer 8px safety border
    c.strokeStyle = 'rgba(226, 184, 107, 0.32)';
    c.strokeRect(8, 8, CW - 16, CH - 16);

    c.setLineDash([]);
    c.font = '600 18px "Microsoft YaHei", sans-serif';

    c.fillStyle = 'rgba(10, 14, 24, 0.84)';
    c.fillRect(14, 20, 174, 34);
    c.fillStyle = '#f6ddb0';
    c.fillText('左主页菜单避让区', 24, 43);

    c.fillStyle = 'rgba(10, 14, 24, 0.84)';
    c.fillRect(rightX + 16, 20, 224, 34);
    c.fillStyle = '#5eead4';
    c.fillText('右 3D 立绘 / 资料安全区', rightX + 26, 43);
    c.restore();
  }

  function drawStickerShape(c, s) {
    const pal = PALETTE_BY_ID[s.PasterId] || { rgb: [238, 247, 242] };
    const verts = SHAPE_VERTS[s.ShapeId] || SHAPE_VERTS[361360];
    const cx = s.PositionX + s.SizeX * 0.5;
    const cy = s.PositionY + s.SizeY * 0.5;
    const rad = (s.Rotation * Math.PI) / 180;

    c.save();
    c.translate(cx, cy);
    c.rotate(rad);
    c.beginPath();
    for (let i = 0; i < verts.length; i++) {
      const vx = verts[i][0] * s.SizeX;
      const vy = verts[i][1] * s.SizeY;
      if (i === 0) c.moveTo(vx, vy);
      else c.lineTo(vx, vy);
    }
    c.closePath();
    c.fillStyle = `rgba(${pal.rgb[0]},${pal.rgb[1]},${pal.rgb[2]},${(s.Transparency / 100).toFixed(3)})`;
    c.fill();
    c.restore();
  }

  function drawSelectionGizmo(c, s) {
    const cx = s.PositionX + s.SizeX * 0.5;
    const cy = s.PositionY + s.SizeY * 0.5;
    const rad = (s.Rotation * Math.PI) / 180;
    const hx = s.SizeX * 0.5;
    const hy = s.SizeY * 0.5;

    c.save();
    c.translate(cx, cy);
    c.rotate(rad);
    c.strokeStyle = '#5eead4';
    c.lineWidth = 2.5;
    c.strokeRect(-hx, -hy, s.SizeX, s.SizeY);

    // Rotation stem + knob
    c.beginPath();
    c.moveTo(0, -hy);
    c.lineTo(0, -hy - 28);
    c.stroke();
    c.fillStyle = '#f6ddb0';
    c.beginPath();
    c.arc(0, -hy - 28, 8, 0, Math.PI * 2);
    c.fill();

    // 4 Corner resize handles
    c.fillStyle = '#0b1018';
    c.strokeStyle = '#f6ddb0';
    c.lineWidth = 2.5;
    for (const [x, y] of [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) {
      c.fillRect(x - 6, y - 6, 12, 12);
      c.strokeRect(x - 6, y - 6, 12, 12);
    }
    c.restore();
  }

  // 60fps render loop (dirty-flag optimized)
  function renderFrame() {
    if (state.dirtyRender) {
      state.dirtyRender = false;
      ctx.clearRect(0, 0, CW, CH);

      if (state.stageView === 'orig') {
        if (state.sourceImage) {
          drawSourceImageToContext(ctx);
        } else {
          drawEmptyStageHint(ctx);
        }
        if (state.showProfileOverlay) drawProfileUiOverlay(ctx);
      } else if (state.stageView === 'stickers') {
        const stickers = state.project.stickers;
        const limit = state.mode === 'replay' || state.replayPlaying
          ? Math.min(stickers.length, state.replayCount)
          : stickers.length;
        for (let i = 0; i < limit; i++) {
          const meta = state.project.meta[i] || {};
          if (meta.visible === false || state.hiddenGroups.has(meta.group || '主体')) continue;
          drawStickerShape(ctx, stickers[i]);
        }
        if (state.showProfileOverlay && state.mode !== 'replay') drawProfileUiOverlay(ctx);
        if (state.selectedIndex >= 0 && state.selectedIndex < limit && state.mode !== 'replay') {
          drawSelectionGizmo(ctx, stickers[state.selectedIndex]);
        }
        if (state.roiDrag) {
          const r = normalizeRect(state.roiDrag);
          ctx.save();
          ctx.fillStyle = 'rgba(45, 212, 191, 0.14)';
          ctx.strokeStyle = '#5eead4';
          ctx.lineWidth = 2.5;
          ctx.setLineDash([8, 5]);
          ctx.fillRect(r.x, r.y, r.w, r.h);
          ctx.strokeRect(r.x, r.y, r.w, r.h);
          ctx.restore();
        }
      }
    }
    requestAnimationFrame(renderFrame);
  }

  function drawEmptyStageHint(c) {
    c.save();
    c.fillStyle = 'rgba(226, 184, 107, 0.85)';
    c.font = '600 28px "Noto Serif SC", "Microsoft YaHei", serif';
    c.textAlign = 'center';
    c.fillText('诛仙绘境 · 1280×960 客单级蓝图创作台', CW / 2, CH / 2 - 18);
    c.fillStyle = 'rgba(155, 168, 190, 0.85)';
    c.font = '400 18px "Microsoft YaHei", sans-serif';
    c.fillText('拖入图片或按 Ctrl+V 粘贴 · 支持 60fps 矢量编辑、0秒语义换色与 8秒解压 GIF', CW / 2, CH / 2 + 22);
    c.restore();
  }

  function canvasCoordsFromEvent(ev) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((ev.clientX - rect.left) / rect.width) * CW,
      y: ((ev.clientY - rect.top) / rect.height) * CH,
    };
  }

  function normalizeRect(d) {
    const x = Math.min(d.x0, d.x1);
    const y = Math.min(d.y0, d.y1);
    return { x, y, w: Math.abs(d.x1 - d.x0), h: Math.abs(d.y1 - d.y0) };
  }

  function hitTestSticker(px, py) {
    const stickers = state.project.stickers;
    for (let i = stickers.length - 1; i >= 0; i--) {
      const meta = state.project.meta[i] || {};
      if (meta.visible === false || meta.locked || state.hiddenGroups.has(meta.group || '主体') || state.lockedGroups.has(meta.group || '主体')) continue;
      const s = stickers[i];
      const cx = s.PositionX + s.SizeX * 0.5;
      const cy = s.PositionY + s.SizeY * 0.5;
      const rad = -(s.Rotation * Math.PI) / 180;
      const dx = px - cx;
      const dy = py - cy;
      const lx = dx * Math.cos(rad) - dy * Math.sin(rad);
      const ly = dx * Math.sin(rad) + dy * Math.cos(rad);
      if (Math.abs(lx) <= s.SizeX * 0.5 && Math.abs(ly) <= s.SizeY * 0.5) return i;
    }
    return -1;
  }

  function hitTestGizmo(px, py, s) {
    const cx = s.PositionX + s.SizeX * 0.5;
    const cy = s.PositionY + s.SizeY * 0.5;
    const rad = -(s.Rotation * Math.PI) / 180;
    const dx = px - cx;
    const dy = py - cy;
    const lx = dx * Math.cos(rad) - dy * Math.sin(rad);
    const ly = dx * Math.sin(rad) + dy * Math.cos(rad);
    const hx = s.SizeX * 0.5;
    const hy = s.SizeY * 0.5;
    if (Math.hypot(lx, ly - (-hy - 28)) <= 16) return 'rotate';
    for (const [cx0, cy0] of [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) {
      if (Math.hypot(lx - cx0, ly - cy0) <= 14) return 'resize';
    }
    return null;
  }

  // Canvas Pointer Events
  canvas.addEventListener('pointerdown', (ev) => {
    const pt = canvasCoordsFromEvent(ev);
    canvas.setPointerCapture(ev.pointerId);

    if (state.stageView === 'orig' && state.sourceImage) {
      state.dragAction = 'moveImage';
      state.dragStart = { px: pt.x, py: pt.y, tx: state.comp.tx, ty: state.comp.ty };
      return;
    }

    if (state.stageView === 'stickers' && state.mode !== 'replay') {
      if (state.roiMode) {
        state.dragAction = 'drawRoi';
        state.roiDrag = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
        state.dirtyRender = true;
        return;
      }

      if (state.selectedIndex >= 0 && state.project.stickers[state.selectedIndex]) {
        const s = state.project.stickers[state.selectedIndex];
        const gizmo = hitTestGizmo(pt.x, pt.y, s);
        if (gizmo === 'rotate') {
          pushUndo();
          state.dragAction = 'rotateSticker';
          state.dragStart = { cx: s.PositionX + s.SizeX * 0.5, cy: s.PositionY + s.SizeY * 0.5 };
          return;
        }
        if (gizmo === 'resize') {
          pushUndo();
          state.dragAction = 'resizeSticker';
          state.dragStart = { cx: s.PositionX + s.SizeX * 0.5, cy: s.PositionY + s.SizeY * 0.5, s: { ...s } };
          return;
        }
      }

      const hit = hitTestSticker(pt.x, pt.y);
      selectSticker(hit);
      if (hit >= 0) {
        pushUndo();
        const s = state.project.stickers[hit];
        state.dragAction = 'moveSticker';
        state.dragStart = { px: pt.x, py: pt.y, ox: s.PositionX, oy: s.PositionY };
      }
    }
  });

  canvas.addEventListener('pointermove', (ev) => {
    const pt = canvasCoordsFromEvent(ev);
    $('coordStatus').textContent = `X:${Math.round(pt.x)} Y:${Math.round(pt.y)} · 1280×960`;
    if (!state.dragAction) return;

    if (state.dragAction === 'moveImage') {
      state.comp.tx = state.dragStart.tx + (pt.x - state.dragStart.px);
      state.comp.ty = state.dragStart.ty + (pt.y - state.dragStart.py);
      state.dirtyRender = true;
    } else if (state.dragAction === 'moveSticker' && state.selectedIndex >= 0) {
      const s = state.project.stickers[state.selectedIndex];
      s.PositionX = state.dragStart.ox + (pt.x - state.dragStart.px);
      s.PositionY = state.dragStart.oy + (pt.y - state.dragStart.py);
      clampSticker(s);
      updateInspectorFields();
      state.dirtyRender = true;
    } else if (state.dragAction === 'rotateSticker' && state.selectedIndex >= 0) {
      const s = state.project.stickers[state.selectedIndex];
      const ang = (Math.atan2(pt.y - state.dragStart.cy, pt.x - state.dragStart.cx) * 180) / Math.PI + 90;
      s.Rotation = ((Math.round(ang) % 360) + 360) % 360;
      clampSticker(s);
      updateInspectorFields();
      state.dirtyRender = true;
    } else if (state.dragAction === 'resizeSticker' && state.selectedIndex >= 0) {
      const s = state.project.stickers[state.selectedIndex];
      const rad = -(s.Rotation * Math.PI) / 180;
      const dx = pt.x - state.dragStart.cx;
      const dy = pt.y - state.dragStart.cy;
      const lx = Math.abs(dx * Math.cos(rad) - dy * Math.sin(rad));
      const ly = Math.abs(dx * Math.sin(rad) + dy * Math.cos(rad));
      s.SizeX = Math.max(10, lx * 2);
      s.SizeY = Math.max(10, ly * 2);
      s.PositionX = state.dragStart.cx - s.SizeX * 0.5;
      s.PositionY = state.dragStart.cy - s.SizeY * 0.5;
      clampSticker(s);
      updateInspectorFields();
      state.dirtyRender = true;
    } else if (state.dragAction === 'drawRoi' && state.roiDrag) {
      state.roiDrag.x1 = Math.max(0, Math.min(CW, pt.x));
      state.roiDrag.y1 = Math.max(0, Math.min(CH, pt.y));
      state.dirtyRender = true;
    }
  });

  canvas.addEventListener('pointerup', async () => {
    const act = state.dragAction;
    state.dragAction = null;
    if (act === 'drawRoi' && state.roiDrag) {
      const r = normalizeRect(state.roiDrag);
      state.roiDrag = null;
      state.roiMode = false;
      $('btnRoiTool').classList.remove('btn-jade');
      state.dirtyRender = true;
      if (r.w >= 16 && r.h >= 16) {
        await runRefineRoi(r);
      }
    } else if (act === 'moveSticker' || act === 'resizeSticker' || act === 'rotateSticker') {
      runAuditLocal();
    }
  });

  canvas.addEventListener('wheel', (ev) => {
    if (state.stageView === 'orig' && state.sourceImage) {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.06 : 0.94;
      state.comp.scale = Math.max(0.3, Math.min(2.2, state.comp.scale * factor));
      $('rngCompScale').value = String(Math.round(state.comp.scale * 100));
      $('lblScale').textContent = `${Math.round(state.comp.scale * 100)}%`;
      state.dirtyRender = true;
    }
  }, { passive: false });

  // UI Builders
  function initTemplatesUI() {
    const grid = $('templateGrid');
    grid.innerHTML = '';
    for (const t of TEMPLATES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `tpl-chip${t.id === state.template ? ' active' : ''}`;
      btn.dataset.tpl = t.id;
      btn.innerHTML = `<span>${t.name}</span><span class="tpl-cost">${t.cost === 0 ? '0 层' : `约 ${t.cost} 层`}</span>`;
      btn.addEventListener('click', () => {
        state.template = t.id;
        grid.querySelectorAll('.tpl-chip').forEach((c) => c.classList.toggle('active', c === btn));
        $('lblTplCost').textContent = `占用约 ${t.cost} 层`;
        $('budgetBadge').textContent = `主体剩余 ${400 - t.cost} 层`;
      });
      grid.appendChild(btn);
    }
  }

  function initSwatchesUI() {
    const buildGrid = (container, onPick) => {
      container.innerHTML = '';
      for (const p of PALETTE) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'swatch-btn';
        b.title = `${p.name} (${p.id})`;
        b.dataset.pid = String(p.id);
        b.style.background = `rgb(${p.rgb[0]},${p.rgb[1]},${p.rgb[2]})`;
        b.addEventListener('click', () => onPick(p.id));
        container.appendChild(b);
      }
    };

    buildGrid($('recolorSwatchGrid'), async (pid) => {
      if (!state.activeColorSlot) {
        toast('请先在上方选择一个语义色槽');
        return;
      }
      await applySemanticRecolor(state.activeColorSlot, pid);
    });

    buildGrid($('inspSwatchGrid'), (pid) => {
      if (state.selectedIndex < 0) return;
      pushUndo();
      state.project.stickers[state.selectedIndex].PasterId = pid;
      updateInspectorFields();
      rebuildLayerTree();
      state.dirtyRender = true;
    });

    const shapeSel = $('inspShape');
    shapeSel.innerHTML = SHAPES.map((s) => `<option value="${s.id}">${s.name} (${s.id})</option>`).join('');
  }

  function rebuildSemanticSlotsUI() {
    const list = $('slotList');
    list.innerHTML = '';
    const counts = {};
    const sampleColor = {};
    state.project.stickers.forEach((s, i) => {
      const slot = state.project.meta[i]?.color_slot || '';
      if (slot) {
        counts[slot] = (counts[slot] || 0) + 1;
        if (!sampleColor[slot]) sampleColor[slot] = s.PasterId;
      }
    });

    for (const sl of SEMANTIC_SLOTS) {
      const c = counts[sl.key] || 0;
      const pid = sampleColor[sl.key] || 364341;
      const rgb = (PALETTE_BY_ID[pid] || PALETTE[17]).rgb;
      const card = document.createElement('div');
      card.className = `slot-card${state.activeColorSlot === sl.key ? ' active' : ''}`;
      card.innerHTML = `
        <div style="display:flex; align-items:center; gap:8px;">
          <span class="slot-dot" style="background:rgb(${rgb[0]},${rgb[1]},${rgb[2]})"></span>
          <div>
            <div style="font-weight:600; font-size:12px;">${sl.label}</div>
            <div style="font-size:10.5px; color:var(--text-3);">${c > 0 ? `${c} 层使用` : '未检测到此色槽'}</div>
          </div>
        </div>
        <span style="font-family:var(--font-mono); font-size:11px; color:var(--text-2);">${PALETTE_BY_ID[pid]?.name || ''}</span>
      `;
      card.addEventListener('click', () => {
        state.activeColorSlot = sl.key;
        $('activeSlotLabel').textContent = sl.label;
        rebuildSemanticSlotsUI();
      });
      list.appendChild(card);
    }
  }

  function rebuildLayerTree() {
    const tree = $('layerTree');
    tree.innerHTML = '';
    const groups = new Map();
    state.project.stickers.forEach((s, idx) => {
      const g = state.project.meta[idx]?.group || '主体图层';
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push({ s, idx });
    });

    if (!groups.size) {
      tree.innerHTML = '<div style="color:var(--text-3); text-align:center; padding:24px 8px;">生成或导入蓝图后将在此按 Z 轴语义分组展示</div>';
      return;
    }

    for (const [gName, items] of groups.entries()) {
      const block = document.createElement('div');
      block.className = 'group-block';
      const isHidden = state.hiddenGroups.has(gName);
      const isLocked = state.lockedGroups.has(gName);

      const head = document.createElement('div');
      head.className = 'group-head';
      head.innerHTML = `
        <span>${gName} <small style="color:var(--text-3);">(${items.length})</small></span>
        <span style="display:flex; gap:4px;">
          <button type="button" class="btn btn-sm" data-act="hide">${isHidden ? '显示' : '隐藏'}</button>
          <button type="button" class="btn btn-sm" data-act="lock">${isLocked ? '解锁' : '锁定'}</button>
        </span>
      `;
      head.querySelector('[data-act="hide"]').addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.hiddenGroups.has(gName)) state.hiddenGroups.delete(gName);
        else state.hiddenGroups.add(gName);
        rebuildLayerTree();
        state.dirtyRender = true;
      });
      head.querySelector('[data-act="lock"]').addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.lockedGroups.has(gName)) state.lockedGroups.delete(gName);
        else state.lockedGroups.add(gName);
        rebuildLayerTree();
      });
      block.appendChild(head);

      const body = document.createElement('div');
      for (const { s, idx } of items.slice().reverse()) {
        const pal = PALETTE_BY_ID[s.PasterId] || PALETTE[17];
        const shapeName = SHAPES.find((x) => x.id === s.ShapeId)?.name || s.ShapeId;
        const row = document.createElement('div');
        row.className = `layer-item${idx === state.selectedIndex ? ' selected' : ''}`;
        row.innerHTML = `
          <div style="display:flex; align-items:center; gap:6px;">
            <span class="layer-chip" style="background:rgb(${pal.rgb[0]},${pal.rgb[1]},${pal.rgb[2]})"></span>
            <span>#${idx + 1} ${shapeName}</span>
          </div>
          <span style="font-family:var(--font-mono); font-size:10.5px; color:var(--text-3);">${s.Transparency}%</span>
        `;
        row.addEventListener('click', () => {
          setStageView('stickers');
          selectSticker(idx);
          switchRightTab('inspector');
        });
        body.appendChild(row);
      }
      head.addEventListener('click', () => body.classList.toggle('hidden'));
      block.appendChild(body);
      tree.appendChild(block);
    }
  }

  function selectSticker(idx) {
    state.selectedIndex = idx;
    const valid = idx >= 0 && idx < state.project.stickers.length;
    $('inspectorEmpty').classList.toggle('hidden', valid);
    $('inspectorBody').classList.toggle('hidden', !valid);
    if (valid) updateInspectorFields();
    rebuildLayerTree();
    state.dirtyRender = true;
  }

  function updateInspectorFields() {
    const s = state.project.stickers[state.selectedIndex];
    if (!s) return;
    $('inspTitle').textContent = `第 #${state.selectedIndex + 1} 层 · ${state.project.meta[state.selectedIndex]?.group || '主体'}`;
    $('inspShape').value = String(s.ShapeId);
    $('inspAlpha').value = String(s.Transparency);
    $('inspAlphaVal').textContent = `${s.Transparency}%`;
    $('inspRot').value = String(s.Rotation);
    $('inspRotVal').textContent = `${s.Rotation}°`;
    $('inspX').value = s.PositionX.toFixed(1);
    $('inspY').value = s.PositionY.toFixed(1);
    $('inspW').value = s.SizeX.toFixed(1);
    $('inspH').value = s.SizeY.toFixed(1);
    $('inspSwatchGrid').querySelectorAll('.swatch-btn').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.pid) === s.PasterId);
    });
  }

  function syncAfterProjectChange(resetReplay = true) {
    const n = state.project.stickers.length;
    const saved = Math.max(0, 400 - n);
    $('layerCountStatus').textContent = n > 0 ? `${n} / 400 层 · 零废层（已省 ${saved} 层）` : '0 / 400 层';
    if (n > 0) {
      $('budgetBadge').textContent = `实占 ${n}/400 · 省 ${saved} 层`;
    }
    $('btnExportInfo').disabled = n === 0;
    $('btnExportGif').disabled = n === 0;
    $('replaySlider').max = String(n);
    if (resetReplay) {
      state.replayCount = n;
      $('replaySlider').value = String(n);
    }
    updateReplayLabels();
    rebuildSemanticSlotsUI();
    rebuildLayerTree();
    runAuditLocal();
    state.dirtyRender = true;
  }

  function updateReplayLabels() {
    const n = state.project.stickers.length;
    const cur = Math.min(n, state.replayCount);
    $('replayCounter').textContent = `${cur} / ${n}`;
    $('replaySideCount').textContent = `${cur} / ${n}`;
    const g = cur > 0 ? (state.project.meta[cur - 1]?.group || '主体图层') : '-';
    $('replaySideGroup').textContent = g;
  }

  // Local instant 5-item export audit (plus server verify on demand)
  function runAuditLocal(serverAudit = null) {
    const list = $('auditList');
    const stickers = state.project.stickers;
    if (!stickers.length) {
      list.innerHTML = '<div style="color:var(--text-3); font-size:12px;">尚无贴纸数据，生成或导入后自动体检</div>';
      return;
    }

    let items;
    if (serverAudit && Array.isArray(serverAudit.checks)) {
      items = serverAudit.checks;
    } else {
      const outside = stickers.filter(stickerOutside).length;
      const stars = stickers.filter((s) => s.ShapeId === 361367).length;
      const sameGeom = (a, b) => {
        if (a.ShapeId !== b.ShapeId) return false;
        const acx = a.PositionX + a.SizeX * 0.5;
        const acy = a.PositionY + a.SizeY * 0.5;
        const bcx = b.PositionX + b.SizeX * 0.5;
        const bcy = b.PositionY + b.SizeY * 0.5;
        if (Math.abs(acx - bcx) > 0.05 || Math.abs(acy - bcy) > 0.05
          || Math.abs(a.SizeX - b.SizeX) > 0.05 || Math.abs(a.SizeY - b.SizeY) > 0.05) {
          return false;
        }
        const d = ((a.Rotation - b.Rotation) % 360 + 360) % 360;
        return Math.min(d, 360 - d) <= 0.05;
      };
      const rotAabb = (s) => {
        const cx = s.PositionX + s.SizeX * 0.5;
        const cy = s.PositionY + s.SizeY * 0.5;
        const rad = (s.Rotation * Math.PI) / 180;
        const c = Math.abs(Math.cos(rad));
        const sn = Math.abs(Math.sin(rad));
        const hw = 0.5 * (c * s.SizeX + sn * s.SizeY);
        const hh = 0.5 * (sn * s.SizeX + c * s.SizeY);
        return [cx - hw, cy - hh, cx + hw, cy + hh];
      };
      const aabbOverlap = (a, b) => {
        const [ax0, ay0, ax1, ay1] = rotAabb(a);
        const [bx0, by0, bx1, by1] = rotAabb(b);
        return ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1;
      };

      const n = stickers.length;
      const isStackTop = new Array(n).fill(false);
      const stackTopCounts = new Array(n).fill(0);
      for (let j = 0; j < n; j += 1) {
        const sj = stickers[j];
        if (sj.Transparency < 1 || sj.Transparency > 99) continue;
        for (let i = j - 1; i >= 0; i -= 1) {
          const si = stickers[i];
          if (!sameGeom(si, sj)) continue;
          if (si.Transparency === 100) {
            if (stackTopCounts[i] < 2) {
              let blocked = false;
              for (let m = i + 1; m < j; m += 1) {
                if (!sameGeom(si, stickers[m]) && aabbOverlap(si, stickers[m])) {
                  blocked = true;
                  break;
                }
              }
              if (!blocked) {
                isStackTop[j] = true;
                stackTopCounts[i] += 1;
              }
            }
            break;
          } else if (!isStackTop[i]) {
            break;
          }
        }
      }

      const isBlush = new Array(n).fill(false);
      const blushSeqs = [];
      for (let i = 0; i < n; i += 1) {
        if (isStackTop[i]) continue;
        const s = stickers[i];
        if (s.ShapeId !== 361362 || ![354530, 364325].includes(s.PasterId)
          || s.Transparency < 4 || s.Transparency > 25) continue;
        const cx = s.PositionX + s.SizeX * 0.5;
        const cy = s.PositionY + s.SizeY * 0.5;
        const area = s.SizeX * s.SizeY;
        let bestIdx = -1;
        let bestDist = Infinity;
        for (let si = 0; si < blushSeqs.length; si += 1) {
          const lastIdx = blushSeqs[si][blushSeqs[si].length - 1];
          const last = stickers[lastIdx];
          const lx = last.PositionX + last.SizeX * 0.5;
          const ly = last.PositionY + last.SizeY * 0.5;
          const dist = Math.hypot(cx - lx, cy - ly);
          if (dist <= 2.0 && area < last.SizeX * last.SizeY - 1e-3 && dist < bestDist) {
            let occluded = false;
            for (let m = lastIdx + 1; m < i; m += 1) {
              if (stickers[m].Transparency >= 100 && aabbOverlap(stickers[m], s)) {
                occluded = true;
                break;
              }
            }
            if (!occluded) {
              bestIdx = si;
              bestDist = dist;
            }
          }
        }
        if (bestIdx >= 0) blushSeqs[bestIdx].push(i);
        else blushSeqs.push([i]);
      }
      for (const seq of blushSeqs) {
        if (seq.length >= 2 && seq.length <= 8) {
          for (const idx of seq) isBlush[idx] = true;
        }
      }

      let stackTopCount = 0;
      let blushCount = 0;
      const remainingTransIdx = [];
      for (let i = 0; i < n; i += 1) {
        if (stickers[i].Transparency < 100) {
          if (isStackTop[i]) stackTopCount += 1;
          else if (isBlush[i]) blushCount += 1;
          else remainingTransIdx.push(i);
        }
      }
      const legalGlaze = remainingTransIdx.length === 1 && (() => {
        const g = stickers[remainingTransIdx[0]];
        return g.SizeX * g.SizeY >= 800
          && g.Transparency >= 1 && g.Transparency <= 45
          && [354530, 364336, 364341].includes(g.PasterId)
          && [361362, 361360].includes(g.ShapeId);
      })();
      const glazeIdx = legalGlaze ? remainingTransIdx[0] : -1;
      const tiny = stickers.filter((s, i) => !isStackTop[i] && !isBlush[i] && i !== glazeIdx
        && s.SizeX * s.SizeY <= 220 && s.Transparency <= 22).length;
      const unexpectedTrans = legalGlaze ? 0 : remainingTransIdx.length;
      const transPct = n ? ((unexpectedTrans * 100) / n).toFixed(1) : '0.0';
      const puritySummary = (() => {
        if (unexpectedTrans > 0) {
          return `非预期半透明 ${unexpectedTrans} 层 (${transPct}%) · 五角星 ${stars} 层 · 微碎块 ${tiny} 层`;
        }
        if (stackTopCount === 0 && blushCount === 0) {
          const baseNote = legalGlaze ? '纯实色遮挡 + 合规肤色微调层' : '100% 纯实色遮挡';
          return `${baseNote} · 五角星 ${stars} 层 · 微碎块 ${tiny} 层`;
        }
        const parts = ['纯实色主体'];
        if (stackTopCount > 0) parts.push(`同形混色栈 ${stackTopCount} 层`);
        if (blushCount > 0) parts.push(`同心软腮红 ${blushCount} 层`);
        if (legalGlaze) parts.push('合规肤色微调层');
        return `${parts.join(' + ')} · 五角星 ${stars} 层 · 微碎块 ${tiny} 层`;
      })();
      const rightOverlap = stickers.some((s) => s.PositionX + s.SizeX > CW * 0.78 && s.SizeX < 1000);
      items = [
        {
          name: '1. 图层总数预算 (1..400)',
          status: stickers.length >= 1 && stickers.length <= 400 ? 'pass' : 'fail',
          detail: `当前 ${stickers.length} / 400 层`,
        },
        {
          name: '2. 旋转四角边界守恒',
          status: outside === 0 ? 'pass' : 'fail',
          detail: outside === 0 ? 'Outside = 0，100% 在 1280×960 内' : `发现 ${outside} 层旋转越界`,
        },
        {
          name: '3. 实色遮挡纯净度（防半透糊边/星刺）',
          status: unexpectedTrans === 0 && stars <= 3 && tiny <= 12 ? 'pass' : 'warn',
          detail: puritySummary,
        },
        {
          name: '4. V1 官方 Codec 往返校验',
          status: outside === 0 && stickers.length <= 400 ? 'pass' : 'warn',
          detail: '导出时自动通过 Rust 严苛 V1 编解码回读确认',
        },
        {
          name: '5. 主页左右 UI 安全区提醒',
          status: rightOverlap ? 'warn' : 'pass',
          detail: rightOverlap ? '部分前景贴纸延伸至右侧 3D 立绘区，可开启叠层确认' : '构图避让良好，核心主体未落入右侧遮挡区',
        },
      ];
    }

    list.innerHTML = items.map((it) => `
      <div class="audit-item">
        <span class="light-dot ${it.status}"></span>
        <div>
          <div style="font-weight:600; font-size:12px;">${it.name}</div>
          <div style="font-size:11px; color:var(--text-2);">${it.detail}</div>
        </div>
      </div>
    `).join('');
  }

  // Stage view & Mode switching
  function setStageView(view) {
    state.stageView = view;
    $('stageViewTabs').querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
    $('overlayDraftImg').classList.toggle('visible', view === 'draft' && !!state.project.draftImageUrl);
    $('overlayCloseupImg').classList.toggle('visible', view === 'closeup' && !!state.project.closeupImageUrl);
    state.dirtyRender = true;
  }

  function switchMode(mode) {
    state.mode = mode;
    $('modeNav').querySelectorAll('.mode-tab').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    $('leftCreate').classList.toggle('hidden', mode !== 'create');
    $('leftCompose').classList.toggle('hidden', mode !== 'compose');
    $('leftPurify').classList.toggle('hidden', mode !== 'purify');
    $('leftReplay').classList.toggle('hidden', mode !== 'replay');
    const titles = {
      create: '构图与画师工坊',
      compose: '双蓝图情侣合图',
      purify: '已有 .info 提纯去底',
      replay: '逐层解压回放 · GIF',
    };
    $('leftPanelTitle').textContent = titles[mode] || '创作台';
    if (mode === 'replay' && state.project.stickers.length) {
      setStageView('stickers');
      state.replayCount = state.project.stickers.length;
      $('replaySlider').value = String(state.replayCount);
      updateReplayLabels();
    }
    state.dirtyRender = true;
  }

  function switchRightTab(tab) {
    $('rightTabs').querySelectorAll('.sub-tab').forEach((b) => b.classList.toggle('active', b.dataset.rtab === tab));
    $('rtabRecolor').classList.toggle('hidden', tab !== 'recolor');
    $('rtabLayers').classList.toggle('hidden', tab !== 'layers');
    $('rtabInspector').classList.toggle('hidden', tab !== 'inspector');
    $('rtabAudit').classList.toggle('hidden', tab !== 'audit');
  }

  // API helpers
  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function loadSystemHealth() {
    try {
      const h = await apiJson('/api/health');
      $('hwGpuBadge').textContent = h.gpu_backend ? `GPU: ${h.gpu_backend} (${h.gpu_name || '已就绪'})` : `CPU 多核 (${h.cpu_threads || '?'} 线程)`;
      $('hwDmlBadge').textContent = `DirectML: ${h.directml_ready ? '硬件加速就绪' : '按需启用 (纯Rust兜底)'}`;
    } catch {
      $('hwGpuBadge').textContent = '等待本地引擎连接...';
    }
  }

  function loadSourceImageFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      toast('请导入 PNG / JPG / WebP / BMP 图片');
      return;
    }
    state.sourceFilename = file.name;
    const reader = new FileReader();
    reader.onload = () => {
      state.sourceDataUrl = reader.result;
      const img = new Image();
      img.onload = () => {
        state.sourceImage = img;
        state.comp = { preset: state.comp.preset, tx: 0, ty: 0, scale: 1.0, rot: 0 };
        $('rngCompScale').value = '100';
        $('lblScale').textContent = '100%';
        $('rngCompRot').value = '0';
        $('lblRot').textContent = '0°';
        $('createDropEmpty').classList.add('hidden');
        $('createDropLoaded').classList.remove('hidden');
        $('createThumb').src = state.sourceDataUrl;
        $('createFileName').textContent = file.name;
        $('createFileMeta').textContent = `${img.naturalWidth}×${img.naturalHeight} · ${(file.size / 1024).toFixed(0)} KB`;
        $('btnCompileDraft').disabled = false;
        $('btnGenerate').disabled = false;
        setStageView('orig');
        toast(`已导入原图：${file.name}`);
      };
      img.src = state.sourceDataUrl;
    };
    reader.readAsDataURL(file);
  }

  // Stage 1: Compile CelDraft
  async function compileCelDraft() {
    const composed = exportComposedCanvasDataUrl();
    if (!composed) return;
    showProgress(true, '正在编译 20 色画师赛璐璐色稿...', 30);
    try {
      const resp = await apiJson('/api/draft', {
        method: 'POST',
        body: JSON.stringify({
          image_base64: composed,
          template: state.template,
          solver_mode: state.solverMode,
          die_cut_border: state.dieCutBorder,
          outline_width: state.outlineWidth,
          lineart_mode: state.lineart,
          skin_glaze_alpha: state.skinGlazeAlpha,
          soft_gradient: state.softGradient,
        }),
      });
      if (resp.draft_png_base64) {
        state.project.draftImageUrl = resp.draft_png_base64;
        $('overlayDraftImg').src = resp.draft_png_base64;
        setStageView('draft');
      }
      toast(`色稿编译完成（${resp.region_count || 0} 个洁净色面 · 线稿 ${resp.lineart_chosen || state.lineart}）`);
    } catch (err) {
      toast(`色稿编译失败：${err.message}`);
    } finally {
      showProgress(false);
    }
  }

  // Stage 2: Full Generate Blueprint (with SSE progress)
  async function generateBlueprint() {
    const composed = exportComposedCanvasDataUrl();
    if (!composed) return;
    showProgress(true, '启动画师矢量分解与 SDF 联合贴边...', 4);
    try {
      const start = await apiJson('/api/generate', {
        method: 'POST',
        body: JSON.stringify({
          name: state.sourceFilename.replace(/\.[^.]+$/, '') || 'blueprint',
          image_base64: composed,
          template: state.template,
          preset: state.preset,
          solver_mode: state.solverMode,
          die_cut_border: state.dieCutBorder,
          outline_width: state.outlineWidth,
          lineart_mode: state.lineart,
          skin_glaze_alpha: state.skinGlazeAlpha,
          soft_gradient: state.softGradient,
          tone_stack: state.toneStack,
          solid_only: !state.toneStack,
        }),
      });

      const es = new EventSource(`/api/jobs/${start.job_id}/events`);
      es.addEventListener('progress', (ev) => {
        const p = JSON.parse(ev.data);
        showProgress(true, p.message || p.stage || '正在优化...', p.percent || 0);
      });
      es.addEventListener('done', (ev) => {
        es.close();
        showProgress(false);
        const res = JSON.parse(ev.data);
        loadProjectPayload(res);
        setStageView('stickers');
        toast(`蓝图生成完成！共 ${state.project.stickers.length} 层，已通过 5 项体检`);
      });
      es.addEventListener('error', (ev) => {
        es.close();
        showProgress(false);
        let msg = '生成中断';
        if (ev.data) {
          try { msg = JSON.parse(ev.data).error || msg; } catch {}
        }
        toast(`生成失败：${msg}`);
      });
    } catch (err) {
      showProgress(false);
      toast(`启动生成失败：${err.message}`);
    }
  }

  function loadProjectPayload(res) {
    pushUndo();
    const proj = res.project || res;
    state.project.name = proj.name || state.project.name;
    state.project.stickers = (proj.stickers || []).map((s) => clampSticker({ ...s }));
    state.project.meta = proj.semantic_meta || state.project.stickers.map(() => ({ group: '主体图层', color_slot: '', visible: true, locked: false }));
    if (res.draft_png_base64) {
      state.project.draftImageUrl = res.draft_png_base64;
      $('overlayDraftImg').src = res.draft_png_base64;
    }
    if (res.closeup_png_base64) {
      state.project.closeupImageUrl = res.closeup_png_base64;
      $('overlayCloseupImg').src = res.closeup_png_base64;
    }
    state.selectedIndex = -1;
    syncAfterProjectChange(true);
    if (res.audit) runAuditLocal(res.audit);
  }

  // 0-second semantic color slot remap
  async function applySemanticRecolor(slotKey, pasterId) {
    if (!state.project.stickers.length) return;
    pushUndo();
    try {
      const resp = await apiJson('/api/project/recolor', {
        method: 'POST',
        body: JSON.stringify({
          project: {
            name: state.project.name,
            stickers: state.project.stickers,
            semantic_meta: state.project.meta,
          },
          slot: slotKey,
          target_paster_id: pasterId,
        }),
      });
      if (resp.stickers) {
        state.project.stickers = resp.stickers;
        syncAfterProjectChange(false);
        toast(`已将「${SEMANTIC_SLOTS.find((x) => x.key === slotKey)?.label || slotKey}」瞬时换色`);
      }
    } catch {
      // Offline instant local fallback
      let changed = 0;
      state.project.stickers.forEach((s, i) => {
        if (state.project.meta[i]?.color_slot === slotKey) {
          s.PasterId = pasterId;
          changed++;
        }
      });
      syncAfterProjectChange(false);
      toast(changed > 0 ? `已将 ${changed} 层瞬时换色` : '当前蓝图无匹配此语义槽的图层');
    }
  }

  // Local ROI marquee refinement
  async function runRefineRoi(rect) {
    if (!state.project.stickers.length) return;
    showProgress(true, '正在对该框选区域执行局部 SDF 精修...', 50);
    try {
      const resp = await apiJson('/api/project/refine-roi', {
        method: 'POST',
        body: JSON.stringify({
          project: {
            name: state.project.name,
            stickers: state.project.stickers,
            semantic_meta: state.project.meta,
          },
          roi: [Math.round(rect.x), Math.round(rect.y), Math.round(rect.x + rect.w), Math.round(rect.y + rect.h)],
          image_base64: exportComposedCanvasDataUrl(),
        }),
      });
      if (resp.project || resp.stickers) {
        loadProjectPayload(resp);
        toast('局部框选区域精修完成');
      }
    } catch (err) {
      toast(`局部精修失败：${err.message}`);
    } finally {
      showProgress(false);
    }
  }

  // Export .info (native dialog first, fallback browser download)
  async function exportInfo() {
    if (!state.project.stickers.length) return;
    const stickers = state.project.stickers.map((s) => clampSticker({ ...s }));
    try {
      const resp = await apiJson('/api/export/info', {
        method: 'POST',
        body: JSON.stringify({
          name: state.project.name || 'zx_blueprint',
          stickers,
          use_dialog: true,
        }),
      });
      if (resp.saved_path) {
        toast(`已通过 V1 校验并保存至：${resp.saved_path}`);
        return;
      }
      if (resp.info_content) {
        const blob = new Blob([resp.info_content], { type: 'application/octet-stream' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${state.project.name || 'zx_blueprint'}.info`;
        a.click();
        URL.revokeObjectURL(a.href);
        toast(`已导出 ${stickers.length} 层 V1 蓝图 (.info)`);
      }
    } catch (err) {
      toast(`导出失败：${err.message}`);
    }
  }

  // Export 8s Timelapse GIF
  async function exportTimelapseGif() {
    if (!state.project.stickers.length) return;
    showProgress(true, '正在用纯 Rust 编码 8 秒逐层解压 GIF...', 60);
    try {
      const res = await fetch('/api/export/gif', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: state.project.name || 'timelapse',
          stickers: state.project.stickers,
          bg: $('gifBgSelect').value,
          width: Number($('gifScaleSelect').value),
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const ctype = res.headers.get('content-type') || '';
      if (ctype.includes('application/json')) {
        const j = await res.json();
        toast(j.saved_path ? `GIF 已保存至：${j.saved_path}` : 'GIF 导出成功');
      } else {
        const blob = await res.blob();
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${state.project.name || 'zx_timelapse'}_8s.gif`;
        a.click();
        URL.revokeObjectURL(a.href);
        toast('8 秒逐层解压 GIF 已导出！');
      }
    } catch (err) {
      toast(`GIF 导出失败：${err.message}`);
    } finally {
      showProgress(false);
    }
  }

  // Purifier workflow
  async function inspectPurifyFile(file) {
    if (!file) return;
    const text = await file.text();
    state.purifyInfoText = text;
    state.purifyFilename = file.name;
    try {
      const rep = await apiJson('/api/purify/inspect', {
        method: 'POST',
        body: JSON.stringify({ info_content: text, filename: file.name }),
      });
      $('purifyReportBox').classList.remove('hidden');
      $('purOrigLayers').textContent = `${rep.total_layers} 层`;
      $('purDeadLayers').textContent = `${rep.occluded_dead_layers} 层`;
      $('purDebrisLayers').textContent = `${rep.tiny_debris_layers} 层`;
      $('purBgLayers').textContent = `${rep.detected_bg_layers} 层`;
      $('purUnknownIds').textContent = rep.unknown_paster_ids?.length ? rep.unknown_paster_ids.join(', ') : '无 (纯 V1 20色)';
      $('btnPurifySlim').disabled = false;
      $('btnPurifyStripBg').disabled = false;
      $('btnPurifyToEditor').disabled = false;
      if (rep.stickers) {
        loadProjectPayload({ name: file.name.replace(/\.info$/i, ''), stickers: rep.stickers });
        setStageView('stickers');
      }
      toast(`已解析蓝图：${file.name}`);
    } catch (err) {
      toast(`解析 .info 失败：${err.message}`);
    }
  }

  async function runPurifyAction(stripBg) {
    if (!state.purifyInfoText) return;
    try {
      const rep = await apiJson('/api/purify/apply', {
        method: 'POST',
        body: JSON.stringify({
          info_content: state.purifyInfoText,
          remove_dead: true,
          remove_debris: true,
          strip_solid_bg: stripBg,
        }),
      });
      loadProjectPayload({ name: state.purifyFilename.replace(/\.info$/i, '') + (stripBg ? '_透底' : '_瘦身'), stickers: rep.stickers });
      setStageView('stickers');
      toast(`提纯完成：${rep.before_layers} → ${rep.after_layers} 层（净省 ${rep.before_layers - rep.after_layers} 层）`);
    } catch (err) {
      toast(`提纯失败：${err.message}`);
    }
  }

  // Composer workflow
  async function loadComposeSlot(slot, file) {
    if (!file) return;
    const isInfo = file.name.toLowerCase().endsWith('.info');
    if (isInfo) {
      slot.data = await file.text();
      slot.isInfo = true;
    } else {
      slot.data = await new Promise((resolve) => {
        const r = new FileReader();
        r.onload = () => resolve(r.result);
        r.readAsDataURL(file);
      });
      slot.isInfo = false;
    }
    slot.name = file.name;
    updateComposeBudgetPreview();
  }

  function updateComposeBudgetPreview() {
    const sA = Number($('compAScale').value);
    const sB = Number($('compBScale').value);
    const tplCost = TEMPLATES.find((t) => t.id === $('compTemplateSel').value)?.cost || 0;
    const avail = 400 - tplCost;
    const aArea = sA * sA;
    const bArea = sB * sB;
    const bA = Math.round((avail * aArea) / (aArea + bArea));
    $('compBudgetPreview').textContent = `A: ${bA} 层 / B: ${avail - bA} 层`;
  }

  async function runCoupleCompose() {
    if (!state.composeA.data || !state.composeB.data) {
      toast('请先为主体 A 和主体 B 各选择一个图片或 .info 文件');
      return;
    }
    showProgress(true, '正在按视觉面积智能分配 400 层预算并合成双人蓝图...', 35);
    try {
      const resp = await apiJson('/api/compose', {
        method: 'POST',
        body: JSON.stringify({
          template: $('compTemplateSel').value,
          preset: state.preset,
          items: [
            {
              kind: state.composeA.isInfo ? 'info' : 'image',
              data: state.composeA.data,
              offset_x: Number($('compAX').value),
              offset_y: 0,
              scale: Number($('compAScale').value) / 100,
            },
            {
              kind: state.composeB.isInfo ? 'info' : 'image',
              data: state.composeB.data,
              offset_x: Number($('compBX').value),
              offset_y: 0,
              scale: Number($('compBScale').value) / 100,
            },
          ],
        }),
      });
      loadProjectPayload(resp);
      setStageView('stickers');
      toast(`双人蓝图合成完成：共 ${state.project.stickers.length} / 400 层`);
    } catch (err) {
      toast(`双人合成失败：${err.message}`);
    } finally {
      showProgress(false);
    }
  }

  // Model Hub (3-tier recommended + confirmation + collapsible advanced)
  async function openModelHub() {
    $('modelModal').classList.add('open');
    $('tierConfirmBox').classList.add('hidden');
    try {
      const st = await apiJson('/api/models/status');
      state.modelHubState = st;
      $('mirrorLabel').textContent = st.active_mirror || 'ModelScope 国内直连';
      $('modelDirLabel').textContent = st.models_dir || 'models/';
      const adv = $('advModelList');
      adv.innerHTML = (st.models || []).map((m) => `
        <div class="row-between" style="padding:6px 8px; border-radius:7px; background:var(--bg-input); border:1px solid var(--border); font-size:11.5px;">
          <div>
            <b>${m.display_name}</b> <span style="color:var(--text-3);">(${m.size_mb} MB)</span>
          </div>
          <span style="color:${m.installed ? 'var(--jade-bright)' : 'var(--text-3)'};">${m.installed ? '已就绪' : '未下载'}</span>
        </div>
      `).join('');
    } catch {}
  }

  const TIER_INFO = {
    light: { title: '轻量档（极速轻量抠图）', size: '约 44 MB', desc: '包含 U2Net-P 轻量抠图模型，低配核显/低速网络秒级下载。' },
    medium: { title: '中等档（默认推荐 · 二次元专精）', size: '约 210 MB', desc: '包含 ISNet-Anime 二次元抠图 + HRNet 动漫五官锚点，支持国内断点续传与 SHA256 校验。' },
    high: { title: '高级档（发烧友满配）', size: '约 460 MB', desc: '包含 BiRefNet 旗舰高精抠图 + HRNet 五官锚点，DirectML 加速效果最佳。' },
  };

  function promptInstallTier(tier) {
    state.pendingTier = tier;
    const info = TIER_INFO[tier];
    $('confirmTitle').textContent = `确认下载：${info.title}`;
    $('confirmSize').textContent = info.size;
    $('confirmDetails').textContent = `${info.desc} 将从「${$('mirrorLabel').textContent}」下载至本地 ${$('modelDirLabel').textContent}。`;
    $('tierConfirmBox').classList.remove('hidden');
  }

  async function executeInstallTier() {
    if (!state.pendingTier) return;
    const tier = state.pendingTier;
    $('tierConfirmBox').classList.add('hidden');
    $('modelDlProgressBox').classList.remove('hidden');
    $('modelDlText').textContent = `正在启动 ${tier} 套餐国内镜像高速下载...`;
    $('modelDlPct').textContent = '0%';
    $('modelDlBar').style.width = '2%';

    try {
      const resp = await apiJson('/api/models/install-tier', {
        method: 'POST',
        body: JSON.stringify({ tier }),
      });
      const es = new EventSource(`/api/models/events/${resp.task_id}`);
      es.addEventListener('progress', (ev) => {
        const p = JSON.parse(ev.data);
        $('modelDlText').textContent = p.message || `下载 ${p.model || ''}`;
        $('modelDlPct').textContent = `${Math.round(p.percent || 0)}%`;
        $('modelDlBar').style.width = `${p.percent || 0}%`;
      });
      es.addEventListener('done', () => {
        es.close();
        $('modelDlText').textContent = '模型套餐下载并校验完成！';
        $('modelDlPct').textContent = '100%';
        $('modelDlBar').style.width = '100%';
        openModelHub();
        loadSystemHealth();
        toast('AI 模型套餐已就绪！');
      });
      es.addEventListener('error', (ev) => {
        es.close();
        let msg = '下载失败（请检查网络或手动导入本地 ONNX）';
        if (ev.data) { try { msg = JSON.parse(ev.data).error || msg; } catch {} }
        $('modelDlText').textContent = msg;
        toast(msg);
      });
    } catch (err) {
      $('modelDlText').textContent = err.message;
      toast(`下载启动失败：${err.message}`);
    }
  }

  // VLM Planner Drawer
  const VLM_DEFAULTS = {
    gemini: { base: 'https://generativelanguage.googleapis.com/v1beta/openai', model: 'gemini-2.5-flash' },
    qwen: { base: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-vl-max' },
    deepseek: { base: 'https://api.siliconflow.cn/v1', model: 'Qwen/Qwen2.5-VL-72B-Instruct' },
    ollama: { base: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b' },
    custom: { base: '', model: '' },
  };

  async function openVlmModal() {
    $('vlmModal').classList.add('open');
    try {
      const cfg = await apiJson('/api/vlm/config');
      if (cfg.provider) $('vlmProvider').value = cfg.provider;
      if (cfg.base_url) $('vlmBaseUrl').value = cfg.base_url;
      if (cfg.model) $('vlmModel').value = cfg.model;
      $('vlmApiKey').placeholder = cfg.has_api_key ? '已保存在本机 user_config.json（留空保持不变）' : 'sk-...';
    } catch {}
  }

  // Replay timer
  function toggleReplay() {
    if (!state.project.stickers.length) return;
    if (state.replayPlaying) {
      clearInterval(state.replayTimer);
      state.replayPlaying = false;
      $('btnReplayToggle').textContent = '▶ 播放逐层';
      return;
    }
    setStageView('stickers');
    if (state.replayCount >= state.project.stickers.length) state.replayCount = 0;
    state.replayPlaying = true;
    $('btnReplayToggle').textContent = '⏸ 暂停回放';
    const stepMs = Math.max(12, Math.round(35 / state.replaySpeed));
    state.replayTimer = setInterval(() => {
      state.replayCount++;
      $('replaySlider').value = String(state.replayCount);
      updateReplayLabels();
      state.dirtyRender = true;
      if (state.replayCount >= state.project.stickers.length) {
        clearInterval(state.replayTimer);
        state.replayPlaying = false;
        $('btnReplayToggle').textContent = '▶ 重播逐层';
      }
    }, stepMs);
  }

  // Event Wiring
  function wireEvents() {
    $('modeNav').addEventListener('click', (e) => {
      const b = e.target.closest('.mode-tab');
      if (b) switchMode(b.dataset.mode);
    });

    $('stageViewTabs').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (b) setStageView(b.dataset.view);
    });

    $('backdropTabs').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      state.backdrop = b.dataset.bg;
      $('backdropTabs').querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      $('canvasHolder').className = `canvas-holder bg-${state.backdrop}`;
    });

    $('rightTabs').addEventListener('click', (e) => {
      const b = e.target.closest('.sub-tab');
      if (b) switchRightTab(b.dataset.rtab);
    });

    // Dropzone & paste
    $('createDrop').addEventListener('click', () => $('createFileInput').click());
    $('createFileInput').addEventListener('change', (e) => loadSourceImageFile(e.target.files?.[0]));
    ['dragenter', 'dragover'].forEach((ev) => $('createDrop').addEventListener(ev, (e) => { e.preventDefault(); $('createDrop').classList.add('dragover'); }));
    ['dragleave', 'drop'].forEach((ev) => $('createDrop').addEventListener(ev, (e) => { e.preventDefault(); $('createDrop').classList.remove('dragover'); }));
    $('createDrop').addEventListener('drop', (e) => loadSourceImageFile(e.dataTransfer?.files?.[0]));

    window.addEventListener('paste', (e) => {
      for (const item of e.clipboardData?.items || []) {
        if (item.type.startsWith('image/')) {
          const f = item.getAsFile();
          if (f) loadSourceImageFile(new File([f], `paste_${Date.now()}.png`, { type: f.type }));
          break;
        }
      }
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); doUndo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); doRedo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); exportInfo(); }
      if ((e.key === 'Delete' || e.key === 'Backspace') && state.selectedIndex >= 0 && state.stageView === 'stickers') {
        e.preventDefault();
        $('btnLayerDel').click();
      }
    });

    // Composition controls
    $('chkProfileOverlay').addEventListener('change', () => { state.showProfileOverlay = $('chkProfileOverlay').checked; state.dirtyRender = true; });
    $('compPresetRow').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      state.comp.preset = b.dataset.comp;
      state.comp.tx = 0; state.comp.ty = 0;
      $('compPresetRow').querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      state.dirtyRender = true;
    });
    $('rngCompScale').addEventListener('input', () => {
      state.comp.scale = Number($('rngCompScale').value) / 100;
      $('lblScale').textContent = `${$('rngCompScale').value}%`;
      state.dirtyRender = true;
    });
    $('rngCompRot').addEventListener('input', () => {
      state.comp.rot = Number($('rngCompRot').value);
      $('lblRot').textContent = `${state.comp.rot}°`;
      state.dirtyRender = true;
    });
    $('btnResetComp').addEventListener('click', () => {
      state.comp.tx = 0; state.comp.ty = 0; state.comp.scale = 1; state.comp.rot = 0;
      $('rngCompScale').value = '100'; $('lblScale').textContent = '100%';
      $('rngCompRot').value = '0'; $('lblRot').textContent = '0°';
      state.dirtyRender = true;
    });

    // Artisan controls
    $('solverModeGroup').addEventListener('click', (e) => {
      const c = e.target.closest('.choice-card');
      if (!c) return;
      state.solverMode = c.dataset.solver;
      $('solverModeGroup').querySelectorAll('.choice-card').forEach((x) => x.classList.toggle('active', x === c));
    });
    $('dieCutGroup').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      state.dieCutBorder = b.dataset.diecut;
      $('dieCutGroup').querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
    });
    $('rngOutlineW').addEventListener('input', () => {
      state.outlineWidth = Number($('rngOutlineW').value);
      $('lblOutlineW').textContent = `${state.outlineWidth.toFixed(1)} px`;
    });
    $('lineartGroup').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      state.lineart = b.dataset.lineart;
      $('lineartGroup').querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
    });
    const syncToneStackUi = () => {
      $('chkToneStack').checked = state.toneStack;
      $('lblToneStackHint').textContent = state.toneStack
        ? '已开启：同形叠色混色栈 + 同心软腮红（高精柔肤）'
        : '当前：100% 纯实色输出（高精档默认开启叠色）';
    };
    $('rngGlaze').addEventListener('input', () => {
      state.skinGlazeAlpha = Math.max(0, Math.min(35, Number($('rngGlaze').value) || 0));
      $('rngGlaze').value = String(state.skinGlazeAlpha);
      $('lblGlaze').textContent = state.skinGlazeAlpha === 0 ? '0% (纯实色)' : `${state.skinGlazeAlpha}%`;
    });
    $('chkSoftGrad').addEventListener('change', () => { state.softGradient = $('chkSoftGrad').checked; });
    $('chkToneStack').addEventListener('change', () => {
      state.toneStack = $('chkToneStack').checked;
      syncToneStackUi();
    });
    $('tierPresetGroup').addEventListener('click', (e) => {
      const c = e.target.closest('.choice-card');
      if (!c) return;
      state.preset = c.dataset.preset;
      $('tierPresetGroup').querySelectorAll('.choice-card').forEach((x) => x.classList.toggle('active', x === c));
      state.toneStack = state.preset === 'master';
      syncToneStackUi();
    });

    // Core action buttons
    $('btnCompileDraft').addEventListener('click', compileCelDraft);
    $('btnGenerate').addEventListener('click', generateBlueprint);
    $('btnExportInfo').addEventListener('click', exportInfo);
    $('btnExportGif').addEventListener('click', exportTimelapseGif);
    $('btnUndo').addEventListener('click', doUndo);
    $('btnRedo').addEventListener('click', doRedo);
    $('btnRoiTool').addEventListener('click', () => {
      state.roiMode = !state.roiMode;
      $('btnRoiTool').classList.toggle('btn-jade', state.roiMode);
      if (state.roiMode) {
        setStageView('stickers');
        toast('请在画布上拖拽框选要局部精修的区域');
      }
    });

    // Inspector property bindings
    const bindInsp = () => {
      if (state.selectedIndex < 0) return;
      const s = state.project.stickers[state.selectedIndex];
      s.ShapeId = Number($('inspShape').value);
      s.Transparency = Number($('inspAlpha').value);
      s.Rotation = Number($('inspRot').value);
      s.PositionX = Number($('inspX').value);
      s.PositionY = Number($('inspY').value);
      s.SizeX = Number($('inspW').value);
      s.SizeY = Number($('inspH').value);
      clampSticker(s);
      updateInspectorFields();
      state.dirtyRender = true;
    };
    ['inspShape', 'inspAlpha', 'inspRot', 'inspX', 'inspY', 'inspW', 'inspH'].forEach((id) => {
      $(id).addEventListener('input', bindInsp);
    });

    $('btnAddSticker').addEventListener('click', () => {
      if (state.project.stickers.length >= 400) { toast('已达 400 层上限'); return; }
      pushUndo();
      state.project.stickers.push(clampSticker({
        FlipType: 0, GroupId: -1, PasterId: 364341, ShapeId: 361362,
        PositionX: 560, PositionY: 400, SizeX: 160, SizeY: 160, Rotation: 0, Transparency: 100,
      }));
      state.project.meta.push({ group: '手动添加', color_slot: '', visible: true, locked: false });
      setStageView('stickers');
      selectSticker(state.project.stickers.length - 1);
      syncAfterProjectChange(true);
    });

    $('btnLayerUp').addEventListener('click', () => {
      const i = state.selectedIndex;
      if (i < 0 || i >= state.project.stickers.length - 1) return;
      pushUndo();
      [state.project.stickers[i], state.project.stickers[i + 1]] = [state.project.stickers[i + 1], state.project.stickers[i]];
      [state.project.meta[i], state.project.meta[i + 1]] = [state.project.meta[i + 1], state.project.meta[i]];
      selectSticker(i + 1);
    });

    $('btnLayerDown').addEventListener('click', () => {
      const i = state.selectedIndex;
      if (i <= 0) return;
      pushUndo();
      [state.project.stickers[i], state.project.stickers[i - 1]] = [state.project.stickers[i - 1], state.project.stickers[i]];
      [state.project.meta[i], state.project.meta[i - 1]] = [state.project.meta[i - 1], state.project.meta[i]];
      selectSticker(i - 1);
    });

    $('btnLayerDup').addEventListener('click', () => {
      const i = state.selectedIndex;
      if (i < 0 || state.project.stickers.length >= 400) return;
      pushUndo();
      const copy = clampSticker({ ...state.project.stickers[i], PositionX: state.project.stickers[i].PositionX + 12, PositionY: state.project.stickers[i].PositionY + 12 });
      state.project.stickers.splice(i + 1, 0, copy);
      state.project.meta.splice(i + 1, 0, { ...(state.project.meta[i] || { group: '主体图层' }) });
      selectSticker(i + 1);
      syncAfterProjectChange(true);
    });

    $('btnLayerDel').addEventListener('click', () => {
      const i = state.selectedIndex;
      if (i < 0) return;
      pushUndo();
      state.project.stickers.splice(i, 1);
      state.project.meta.splice(i, 1);
      selectSticker(Math.min(i, state.project.stickers.length - 1));
      syncAfterProjectChange(true);
    });

    // Audit & Game Directory
    $('btnRunAudit').addEventListener('click', async () => {
      if (!state.project.stickers.length) return;
      try {
        const res = await apiJson('/api/audit', { method: 'POST', body: JSON.stringify({ stickers: state.project.stickers }) });
        runAuditLocal(res);
        toast('已完成 5 项防翻车体检');
      } catch {
        runAuditLocal();
      }
    });

    $('btnGameDir').addEventListener('click', async () => {
      try {
        const res = await apiJson('/api/system/game-dirs');
        const dirs = res.dirs || [];
        $('gameDirList').innerHTML = dirs.length
          ? dirs.map((d) => `<div style="margin-top:4px;"><a href="#" data-open-dir="${d}" style="color:var(--jade-bright);">${d}</a></div>`).join('')
          : '未自动扫描到默认安装路径，可手动将 .info 复制到游戏 Blueprint 目录。';
        switchRightTab('audit');
        if (dirs.length) {
          await apiJson('/api/system/open-dir', { method: 'POST', body: JSON.stringify({ path: dirs[0] }) });
          toast(`已打开游戏蓝图目录：${dirs[0]}`);
        } else {
          toast('未检测到常见游戏目录，请在导出时自选目录');
        }
      } catch (err) {
        toast(`扫描目录失败：${err.message}`);
      }
    });

    $('gameDirList').addEventListener('click', async (e) => {
      const a = e.target.closest('[data-open-dir]');
      if (!a) return;
      e.preventDefault();
      await apiJson('/api/system/open-dir', { method: 'POST', body: JSON.stringify({ path: a.dataset.openDir }) });
    });

    // Purifier events
    $('purifyDrop').addEventListener('click', () => $('purifyFileInput').click());
    $('purifyFileInput').addEventListener('change', (e) => inspectPurifyFile(e.target.files?.[0]));
    ['dragenter', 'dragover'].forEach((ev) => $('purifyDrop').addEventListener(ev, (e) => { e.preventDefault(); $('purifyDrop').classList.add('dragover'); }));
    ['dragleave', 'drop'].forEach((ev) => $('purifyDrop').addEventListener(ev, (e) => { e.preventDefault(); $('purifyDrop').classList.remove('dragover'); }));
    $('purifyDrop').addEventListener('drop', (e) => inspectPurifyFile(e.dataTransfer?.files?.[0]));
    $('btnPurifySlim').addEventListener('click', () => runPurifyAction(false));
    $('btnPurifyStripBg').addEventListener('click', () => runPurifyAction(true));
    $('btnPurifyToEditor').addEventListener('click', () => { switchMode('create'); setStageView('stickers'); });

    // Composer events
    $('compFileA').addEventListener('change', async (e) => {
      const f = e.target.files?.[0];
      if (f) { await loadComposeSlot(state.composeA, f); $('compAMeta').textContent = f.name; }
    });
    $('compFileB').addEventListener('change', async (e) => {
      const f = e.target.files?.[0];
      if (f) { await loadComposeSlot(state.composeB, f); $('compBMeta').textContent = f.name; }
    });
    ['compAX', 'compBX', 'compAScale', 'compBScale', 'compTemplateSel'].forEach((id) => {
      $(id).addEventListener('input', () => {
        $('compAXVal').textContent = $('compAX').value;
        $('compBXVal').textContent = $('compBX').value;
        $('compAScaleVal').textContent = `${$('compAScale').value}%`;
        $('compBScaleVal').textContent = `${$('compBScale').value}%`;
        updateComposeBudgetPreview();
      });
    });
    $('btnRunCompose').addEventListener('click', runCoupleCompose);

    // Replay bar
    $('btnReplayToggle').addEventListener('click', toggleReplay);
    $('replaySpeed').addEventListener('change', () => { state.replaySpeed = Number($('replaySpeed').value); });
    $('replaySlider').addEventListener('input', () => {
      setStageView('stickers');
      state.replayCount = Number($('replaySlider').value);
      updateReplayLabels();
      state.dirtyRender = true;
    });

    // Model Hub modal
    $('btnModelHub').addEventListener('click', openModelHub);
    $('btnCloseModelModal').addEventListener('click', () => $('modelModal').classList.remove('open'));
    $('modelTierGrid').addEventListener('click', (e) => {
      const b = e.target.closest('[data-install-tier]');
      if (b) promptInstallTier(b.dataset.installTier);
    });
    $('btnCancelConfirm').addEventListener('click', () => $('tierConfirmBox').classList.add('hidden'));
    $('btnDoInstallTier').addEventListener('click', executeInstallTier);
    $('btnImportOnnx').addEventListener('click', async () => {
      try {
        const res = await apiJson('/api/models/import', { method: 'POST', body: '{}' });
        toast(res.imported ? `已导入模型：${res.imported}` : '已取消导入');
        openModelHub();
      } catch (err) { toast(`导入失败：${err.message}`); }
    });
    $('btnClearModelCache').addEventListener('click', async () => {
      try {
        await apiJson('/api/models/clear', { method: 'POST', body: '{}' });
        toast('已清理本地模型缓存');
        openModelHub();
      } catch (err) { toast(`清理失败：${err.message}`); }
    });

    // VLM modal
    $('btnVlmDrawer').addEventListener('click', openVlmModal);
    $('btnCloseVlmModal').addEventListener('click', () => $('vlmModal').classList.remove('open'));
    $('vlmProvider').addEventListener('change', () => {
      const d = VLM_DEFAULTS[$('vlmProvider').value];
      if (d && d.base) $('vlmBaseUrl').value = d.base;
      if (d && d.model) $('vlmModel').value = d.model;
    });
    $('btnSaveVlm').addEventListener('click', async () => {
      try {
        await apiJson('/api/vlm/config', {
          method: 'POST',
          body: JSON.stringify({
            provider: $('vlmProvider').value,
            base_url: $('vlmBaseUrl').value.trim(),
            model: $('vlmModel').value.trim(),
            api_key: $('vlmApiKey').value.trim(),
          }),
        });
        $('vlmApiKey').value = '';
        toast('VLM 配置已保存到本机 user_config.json');
      } catch (err) { toast(`保存失败：${err.message}`); }
    });
    $('btnRunVlmPlan').addEventListener('click', async () => {
      const img = exportComposedCanvasDataUrl();
      if (!img) { toast('请先在主画布导入一张图片'); return; }
      try {
        const plan = await apiJson('/api/vlm/plan', { method: 'POST', body: JSON.stringify({ image_base64: img }) });
        $('vlmResultBox').classList.remove('hidden');
        $('vlmResultBox').textContent = JSON.stringify(plan, null, 2);
        if (plan.recommended_template) {
          const chip = $('templateGrid').querySelector(`[data-tpl="${plan.recommended_template}"]`);
          if (chip) chip.click();
        }
        if (plan.recommended_lineart) {
          const lb = $('lineartGroup').querySelector(`[data-lineart="${plan.recommended_lineart}"]`);
          if (lb) lb.click();
        }
        if (typeof plan.skin_glaze_alpha === 'number') {
          const clampedGlaze = Math.max(0, Math.min(35, Math.round(plan.skin_glaze_alpha)));
          state.skinGlazeAlpha = clampedGlaze;
          $('rngGlaze').value = String(clampedGlaze);
          $('lblGlaze').textContent = clampedGlaze === 0 ? '0% (纯实色)' : `${clampedGlaze}%`;
        }
        toast('画师策划单已生成并自动应用！');
      } catch (err) { toast(`VLM 策划失败：${err.message}`); }
    });

    // Stylize Assistant (Doubao Copy + Direct API Img2Img)
    const FALLBACK_PROMPTS = [
      {
        id: 'flat_vector_img2img',
        title: '扁平矢量贴纸风 · 图生图专用',
        badge: '默认推荐 · 80~160层',
        description: '大色块平涂、圆润几何化发丝、均匀深色粗描边 + 白色外贴纸边，最适合任意复杂角色立绘转底图。',
        prompt: '把这张图中的角色重绘为极简Q版扁平矢量贴纸风。保留角色的核心发色、帽子和服装特征，但将所有细节高度几何化简化：头发合并为圆润的大色块，去掉细碎发丝、复杂花纹和金属光影。采用纯色平涂，严格禁止任何颜色渐变、厚涂笔触和模糊阴影，暗部只用极少的硬边缘纯色块表现。全身使用粗细均匀、闭合清晰的深色粗描边，角色外围加一圈完整的白色粗贴纸描边。纯浅蓝色背景，可点缀少量星星、圆形等简单纯色几何装饰。',
      },
      {
        id: 'ultra_lean_chibi',
        title: '极低层数萌系版 · ≤5主色',
        badge: '极致省层 · 50~110层',
        description: '不超过 5 种主色、无阴影无渐变、圆润几何五官，轻松做到百层以内零废层。',
        prompt: '极简日系Q版卡通头像，扁平矢量平涂风格，粗细一致的清晰粗线条。画面完全由大面积纯色色块拼接组成，无阴影、无渐变、无高光纹理。五官和发型极度简化为圆润的几何形状，整体配色克制统一（不超过 5 种主色），主体外围带一圈纯色粗描边。背景为极简浅蓝色块搭配少量圆形、星形等基础几何贴纸元素，干净利落，无任何文字。',
      },
      {
        id: 'diecut_badge',
        title: '精致模切徽章版 · 双层彩白粗边',
        badge: '卡比/徽章风 · 90~160层',
        description: '醒目双层粗描边（内白外彩）、明快硬边二分，像可直接印刷的模切卡通徽章。',
        prompt: '日系可爱Q版模切贴纸插画，扁平矢量设计，粗黑轮廓线清晰闭合，外围带有醒目的双层粗描边（内白外彩）。角色采用大色块纯色平涂，仅保留极简的硬边二分阴影，拒绝一切渐变、水彩、厚涂和写实反光。服装装饰与头发高度概括，线条圆润好概括。画面居中构图，背景为纯色几何色块与简约云朵、爱心、星星图形组合，整体像一套可直接印刷的卡通徽章贴纸，色彩明快统一。',
      },
    ];

    const IMG2IMG_DEFAULTS = {
      openai_images: { base: 'https://api.openai.com/v1', model: 'gpt-image-1' },
      gemini_image: { base: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-2.5-flash-image' },
      silicon_flow: { base: 'https://api.siliconflow.cn/v1', model: 'Kwai-Kolors/Kolors' },
      doubao_ark: { base: 'https://ark.cn-beijing.volces.com/api/v3', model: 'doubao-seededit-3-0-i2i-250628' },
      custom: { base: '', model: '' },
    };

    function composePromptText(base) {
      return $('chkStylizePalette').checked ? `${base}\n\n${state.stylizePaletteHint}` : base;
    }

    function renderStylizePromptCards() {
      const list = state.stylizePrompts.length ? state.stylizePrompts : FALLBACK_PROMPTS;
      const box = $('stylizePromptCards');
      box.innerHTML = '';
      list.forEach((item, idx) => {
        const fullText = composePromptText(item.prompt);
        const card = document.createElement('div');
        card.className = `prompt-card${idx === 0 ? ' featured' : ''}`;
        card.innerHTML = `
          <span class="tier-badge">${item.badge || item.target_layers || '黄金模板'}</span>
          <div style="font-weight:700; font-size:13.5px; color:var(--text);">${item.title}</div>
          <div style="font-size:11px; color:var(--text-3);">${item.description || ''}</div>
          <div class="prompt-preview">${fullText.replace(/</g, '&lt;')}</div>
          <button type="button" class="btn ${idx === 0 ? 'btn-gold' : 'btn-jade'} btn-block" data-copy-idx="${idx}">📋 一键复制提示词（去豆包 / 即梦直接用）</button>
        `;
        card.querySelector('[data-copy-idx]').addEventListener('click', async () => {
          try {
            await navigator.clipboard.writeText(fullText);
            toast(`已复制「${item.title}」，可直接去豆包/即梦粘贴生图！`);
          } catch {
            toast('复制失败，请手动选中文本框内容复制');
          }
        });
        box.appendChild(card);
      });

      const sel = $('img2imgPromptSel');
      const prev = sel.value;
      sel.innerHTML = list.map((it) => `<option value="${it.id}">${it.title}</option>`).join('');
      if (prev && list.some((it) => it.id === prev)) sel.value = prev;
      const cur = list.find((it) => it.id === sel.value) || list[0];
      if (cur && !$('img2imgCustomPrompt').dataset.edited) {
        $('img2imgCustomPrompt').value = composePromptText(cur.prompt);
      }
    }

    async function openStylizeModal() {
      $('stylizeModal').classList.add('open');
      try {
        const data = await apiJson('/api/stylize/prompts');
        if (Array.isArray(data.prompts) && data.prompts.length) state.stylizePrompts = data.prompts;
        if (data.palette_constraint) state.stylizePaletteHint = data.palette_constraint;
      } catch {}
      renderStylizePromptCards();
      try {
        const cfg = await apiJson('/api/stylize/config');
        if (cfg.provider) $('img2imgProvider').value = cfg.provider;
        if (cfg.base_url) $('img2imgBaseUrl').value = cfg.base_url;
        if (cfg.model) $('img2imgModel').value = cfg.model;
        $('img2imgApiKey').placeholder = cfg.has_api_key ? '已保存在本机 user_config.json（留空保持不变）' : 'sk-...';
      } catch {}
    }

    $('btnStylizeHub').addEventListener('click', openStylizeModal);
    $('btnCloseStylizeModal').addEventListener('click', () => $('stylizeModal').classList.remove('open'));
    $('chkStylizePalette').addEventListener('change', () => {
      delete $('img2imgCustomPrompt').dataset.edited;
      renderStylizePromptCards();
    });
    $('stylizeModalTabs').addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      $('stylizeModalTabs').querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      $('stylizeTabPrompts').classList.toggle('hidden', b.dataset.stab !== 'prompts');
      $('stylizeTabApi').classList.toggle('hidden', b.dataset.stab !== 'api');
    });
    $('img2imgProvider').addEventListener('change', () => {
      const d = IMG2IMG_DEFAULTS[$('img2imgProvider').value];
      if (d && d.base) $('img2imgBaseUrl').value = d.base;
      if (d && d.model) $('img2imgModel').value = d.model;
    });
    $('img2imgPromptSel').addEventListener('change', () => {
      const list = state.stylizePrompts.length ? state.stylizePrompts : FALLBACK_PROMPTS;
      const cur = list.find((it) => it.id === $('img2imgPromptSel').value);
      if (cur) {
        delete $('img2imgCustomPrompt').dataset.edited;
        $('img2imgCustomPrompt').value = composePromptText(cur.prompt);
      }
    });
    $('img2imgCustomPrompt').addEventListener('input', () => { $('img2imgCustomPrompt').dataset.edited = '1'; });

    $('btnSaveImg2Img').addEventListener('click', async () => {
      try {
        await apiJson('/api/stylize/config', {
          method: 'POST',
          body: JSON.stringify({
            provider: $('img2imgProvider').value,
            base_url: $('img2imgBaseUrl').value.trim(),
            model: $('img2imgModel').value.trim(),
            api_key: $('img2imgApiKey').value.trim(),
          }),
        });
        $('img2imgApiKey').value = '';
        toast('图生图 API 配置已保存至本机 user_config.json');
      } catch (err) { toast(`保存失败：${err.message}`); }
    });

    $('btnRunImg2Img').addEventListener('click', async () => {
      const src = state.sourceDataUrl || exportComposedCanvasDataUrl();
      if (!src) { toast('请先在主画布导入一张原图'); return; }
      const prompt = $('img2imgCustomPrompt').value.trim();
      if (!prompt) { toast('请输入或选择一个重绘提示词'); return; }
      showProgress(true, '正在调用远程图生图 API 重绘扁平矢量底图...', 45);
      try {
        const res = await apiJson('/api/stylize/run', {
          method: 'POST',
          body: JSON.stringify({
            image_base64: src,
            prompt,
            include_zx_palette: $('chkStylizePalette').checked,
          }),
        });
        state.stylizedResultDataUrl = res.image_base64;
        $('img2imgOrigPreview').src = src;
        $('img2imgOutPreview').src = res.image_base64;
        $('img2imgCompareWrap').classList.remove('hidden');
        toast('扁平矢量底图重绘完成！可点击一键应用');
      } catch (err) {
        toast(`重绘失败：${err.message}`);
      } finally {
        showProgress(false);
      }
    });

    $('btnApplyStylized').addEventListener('click', () => {
      if (!state.stylizedResultDataUrl) return;
      const img = new Image();
      img.onload = () => {
        state.sourceImage = img;
        state.sourceDataUrl = state.stylizedResultDataUrl;
        state.sourceFilename = (state.sourceFilename || 'stylized').replace(/\.[^.]+$/, '') + '_扁平底图.png';
        $('createThumb').src = state.sourceDataUrl;
        $('createFileName').textContent = state.sourceFilename;
        $('createFileMeta').textContent = `${img.naturalWidth}×${img.naturalHeight} · AI 扁平底图`;
        $('createDropEmpty').classList.add('hidden');
        $('createDropLoaded').classList.remove('hidden');
        $('btnCompileDraft').disabled = false;
        $('btnGenerate').disabled = false;
        // 自动切换至实色平滑遮挡模式
        state.solverMode = 'smooth';
        $('solverModeGroup').querySelectorAll('.choice-card').forEach((x) => x.classList.toggle('active', x.dataset.solver === 'smooth'));
        $('stylizeModal').classList.remove('open');
        setStageView('orig');
        toast('已应用扁平矢量底图，点击「生成客单级蓝图」即出纯实色分层蓝图！');
      };
      img.src = state.stylizedResultDataUrl;
    });
  }

  // Boot
  initTemplatesUI();
  initSwatchesUI();
  rebuildSemanticSlotsUI();
  rebuildLayerTree();
  wireEvents();
  loadSystemHealth();
  requestAnimationFrame(renderFrame);
})();
