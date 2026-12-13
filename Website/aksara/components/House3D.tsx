"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { formatIDR, formatShortIDR, type Language, type PredictResponse } from "@/lib/types";

export interface House3DSpecs {
  luas_tanah_m2: number;
  luas_bangunan_m2: number;
  jumlah_kamar_tidur: number;
  jumlah_kamar_mandi: number;
  kecamatan: string;
  kelurahan: string;
}

interface House3DProps {
  language: Language;
  specs: House3DSpecs;
  result?: PredictResponse | null;
}

type CameraView = "iso" | "front" | "top";
type LightingMode = "day" | "dusk";
type TierKey = "compact" | "family" | "luxury";

function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v));
}

function getTier(specs: House3DSpecs): {
  tier: TierKey;
  stories: 1 | 2;
  labelId: string;
  labelEn: string;
  glbPath: string;
} {
  const lt = Math.max(specs.luas_tanah_m2 || 120, 30);
  const lb = Math.max(specs.luas_bangunan_m2 || 90, 24);
  const kt = Math.max(specs.jumlah_kamar_tidur || 3, 1);

  if (lb >= 170 || (lb >= 145 && lt >= 200) || kt >= 5) {
    return {
      tier: "luxury",
      stories: 2,
      labelId: "Hunian Mewah · 2 Lantai",
      labelEn: "Luxury Villa · 2 Stories",
      glbPath: "/models/house-luxury.glb",
    };
  }
  if (lb >= 75 || lb > lt * 0.72 || kt >= 3) {
    const twoStory = lb >= 85 || lb > lt * 0.7;
    return {
      tier: "family",
      stories: twoStory ? 2 : 1,
      labelId: twoStory ? "Rumah Keluarga · 2 Lantai" : "Rumah Keluarga · 1 Lantai",
      labelEn: twoStory ? "Family Home · 2 Stories" : "Family Home · 1 Story",
      glbPath: "/models/house-family.glb",
    };
  }
  return {
    tier: "compact",
    stories: 1,
    labelId: "Minimalis · 1 Lantai",
    labelEn: "Minimalist · 1 Story",
    glbPath: "/models/house-compact.glb",
  };
}

/** Generate crisp procedural CanvasTextures for true PBR surface detail without external image dependencies. */
function createArchitecturalTextures() {
  function makeCanvas(w: number, h: number, draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    if (ctx) draw(ctx, w, h);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  // 1. Warm architectural stucco plaster (balanced tone, never overexposed)
  const plasterTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#E5DCD2";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 3600; i++) {
      const x = Math.random() * w;
      const y = Math.random() * h;
      const alpha = Math.random() * 0.055;
      ctx.fillStyle = Math.random() > 0.5 ? `rgba(92,76,62,${alpha})` : `rgba(255,250,244,${alpha})`;
      ctx.fillRect(x, y, 2, 2);
    }
  });
  plasterTex.repeat.set(3, 3);

  // 2. Natural teak wood planks
  const woodTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#A97149";
    ctx.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 2) {
      const shade = Math.sin(y * 0.14) * 10 + (Math.random() - 0.5) * 14;
      ctx.fillStyle = `rgb(${168 + shade}, ${112 + shade * 0.7}, ${72 + shade * 0.45})`;
      ctx.fillRect(0, y, w, 2);
    }
    ctx.fillStyle = "rgba(55,32,18,0.22)";
    for (let p = 0; p < h; p += 32) ctx.fillRect(0, p, w, 1.5);
  });
  woodTex.repeat.set(2, 2);

  // 3. Stacked basalt stone cladding
  const stoneTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#3E3835";
    ctx.fillRect(0, 0, w, h);
    const rows = 12;
    const rh = h / rows;
    for (let r = 0; r < rows; r++) {
      let x = (r % 2) * -28;
      while (x < w) {
        const bw = 42 + Math.random() * 36;
        const v = 58 + Math.floor(Math.random() * 26);
        ctx.fillStyle = `rgb(${v + 4}, ${v}, ${v - 3})`;
        ctx.fillRect(x + 1, r * rh + 1, bw - 2, rh - 2);
        x += bw;
      }
    }
  });
  stoneTex.repeat.set(2, 2);

  // 4. Standing-seam dark slate roof ribs
  const roofTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#292524";
    ctx.fillRect(0, 0, w, h);
    for (let x = 0; x < w; x += 16) {
      ctx.fillStyle = "rgba(255,255,255,0.06)";
      ctx.fillRect(x, 0, 2, h);
      ctx.fillStyle = "rgba(0,0,0,0.28)";
      ctx.fillRect(x + 2, 0, 2, h);
    }
  });
  roofTex.repeat.set(4, 2);

  // 5. Cobblestone / modern concrete paver driveway
  const paverTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#7D7772";
    ctx.fillRect(0, 0, w, h);
    const step = 32;
    for (let y = 0; y < h; y += step) {
      const off = ((y / step) % 2) * 16;
      for (let x = -16; x < w; x += step) {
        const shade = 132 + Math.floor(Math.random() * 18);
        ctx.fillStyle = `rgb(${shade + 4}, ${shade}, ${shade - 4})`;
        ctx.fillRect(x + off + 1.5, y + 1.5, step - 3, step - 3);
      }
    }
  });
  paverTex.repeat.set(2.5, 3.5);

  // 6. Soft manicured lawn texture
  const grassTex = makeCanvas(256, 256, (ctx, w, h) => {
    ctx.fillStyle = "#5B7D55";
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 4500; i++) {
      const x = Math.random() * w;
      const y = Math.random() * h;
      const g = 104 + Math.floor(Math.random() * 34);
      ctx.fillStyle = `rgba(${g - 24}, ${g}, ${g - 32}, 0.55)`;
      ctx.fillRect(x, y, 2, 3);
    }
  });
  grassTex.repeat.set(4, 4);

  return { plasterTex, woodTex, stoneTex, roofTex, paverTex, grassTex };
}

/** Build a high-craft architectural house procedurally with PBR textures, recessed interiors, carport car, and tropical landscaping. */
function buildProceduralHouse(
  specs: House3DSpecs,
  isDusk: boolean,
  textures: ReturnType<typeof createArchitecturalTextures>
): { group: THREE.Group; waterMesh: THREE.Mesh | null } {
  const group = new THREE.Group();
  let waterMesh: THREE.Mesh | null = null;

  const lt = clamp(specs.luas_tanah_m2 || 120, 45, 450);
  const lb = clamp(specs.luas_bangunan_m2 || 90, 24, 420);
  const kt = clamp(specs.jumlah_kamar_tidur || 3, 1, 8);
  const { tier, stories } = getTier(specs);

  const plotScale = clamp(Math.sqrt(lt) / 11.2, 0.8, 1.44);
  const lotW = 7.6 * plotScale;
  const lotD = 8.0 * plotScale;

  // PBR Materials
  const plinthMat = new THREE.MeshStandardMaterial({ color: 0xc9beb3, roughness: 0.86, metalness: 0.03 });
  const plinthTrimMat = new THREE.MeshStandardMaterial({ color: 0x342e2b, roughness: 0.74, metalness: 0.1 });
  const grassMat = new THREE.MeshStandardMaterial({
    map: textures.grassTex,
    color: isDusk ? 0x5d7260 : 0xdbe6d5,
    roughness: 0.95,
  });
  const paverMat = new THREE.MeshStandardMaterial({
    map: textures.paverTex,
    color: isDusk ? 0x8a847e : 0xcfc7be,
    roughness: 0.88,
  });
  const plasterMat = new THREE.MeshStandardMaterial({
    map: textures.plasterTex,
    roughness: 0.82,
    metalness: 0.01,
  });
  const warmAccentMat = new THREE.MeshStandardMaterial({ color: 0xd6c8b8, roughness: 0.82 });
  const stoneMat = new THREE.MeshStandardMaterial({
    map: textures.stoneTex,
    roughness: 0.86,
    metalness: 0.08,
  });
  const woodMat = new THREE.MeshStandardMaterial({
    map: textures.woodTex,
    roughness: 0.56,
    metalness: 0.05,
  });
  const darkWoodMat = new THREE.MeshStandardMaterial({
    map: textures.woodTex,
    color: 0x7c5439,
    roughness: 0.58,
  });
  const roofMat = new THREE.MeshStandardMaterial({
    map: textures.roofTex,
    roughness: 0.54,
    metalness: 0.28,
  });
  const terracottaMat = new THREE.MeshStandardMaterial({ color: 0xaa6f52, roughness: 0.68 });
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x201d1c, roughness: 0.34, metalness: 0.65 });
  const chromeMat = new THREE.MeshStandardMaterial({ color: 0xd8dce2, roughness: 0.22, metalness: 0.88 });

  // True physical translucent architectural glass + glowing interior backdrop!
  const realGlassMat = new THREE.MeshPhysicalMaterial({
    color: isDusk ? 0xffe4bc : 0x9ec0d4,
    transparent: true,
    opacity: isDusk ? 0.38 : 0.52,
    roughness: 0.06,
    metalness: 0.12,
    reflectivity: 0.95,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
  });
  const interiorRoomMat = new THREE.MeshStandardMaterial({
    color: isDusk ? 0xffcb84 : 0xd8c8b6,
    emissive: isDusk ? 0xffa43c : 0xffe5bf,
    emissiveIntensity: isDusk ? 1.45 : 0.24,
    roughness: 0.85,
  });
  const ledStripMat = new THREE.MeshStandardMaterial({
    color: 0xfff3d6,
    emissive: 0xffba63,
    emissiveIntensity: isDusk ? 2.6 : 0.35,
  });
  const railingGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xd6e9f2,
    transparent: true,
    opacity: 0.34,
    roughness: 0.08,
    metalness: 0.1,
    clearcoat: 1.0,
  });
  const foliageDarkMat = new THREE.MeshStandardMaterial({
    color: isDusk ? 0x29432b : 0x3b633c,
    roughness: 0.84,
  });
  const foliageMidMat = new THREE.MeshStandardMaterial({
    color: isDusk ? 0x3b5c3a : 0x56844e,
    roughness: 0.82,
  });
  const foliageLightMat = new THREE.MeshStandardMaterial({
    color: isDusk ? 0x4b7044 : 0x739c5f,
    roughness: 0.8,
  });

  function addBox(
    w: number,
    h: number,
    d: number,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    cast = true,
    receive = true
  ) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    m.position.set(x, y, z);
    m.castShadow = cast;
    m.receiveShadow = receive;
    group.add(m);
    return m;
  }

  /** Architectural recessed window with glowing interior cavity + mullion frame + reflective glass pane */
  function addArchitecturalWindow(
    w: number,
    h: number,
    x: number,
    y: number,
    z: number,
    rotY = 0,
    mullions = 1
  ) {
    const wg = new THREE.Group();
    wg.position.set(x, y, z);
    wg.rotation.y = rotY;

    const frameD = 0.16;
    const border = 0.065;

    // Warm recessed interior room backing
    const back = new THREE.Mesh(new THREE.PlaneGeometry(w - border, h - border), interiorRoomMat);
    back.position.z = -0.05;
    wg.add(back);

    // Subtle interior furniture silhouette bar inside room for depth
    const sofa = new THREE.Mesh(new THREE.BoxGeometry(w * 0.42, h * 0.2, 0.06), darkWoodMat);
    sofa.position.set(-w * 0.12, -h * 0.3, -0.02);
    wg.add(sofa);

    // Reflective physical glass pane
    const glass = new THREE.Mesh(new THREE.BoxGeometry(w - border, h - border, 0.02), realGlassMat);
    glass.position.z = 0.02;
    wg.add(glass);

    // Sleek dark aluminum outer frame + sill
    const top = new THREE.Mesh(new THREE.BoxGeometry(w + 0.02, border, frameD), frameMat);
    top.position.y = h / 2 - border / 2;
    const bot = new THREE.Mesh(new THREE.BoxGeometry(w + 0.06, border + 0.015, frameD + 0.04), frameMat);
    bot.position.y = -h / 2 + border / 2;
    const left = new THREE.Mesh(new THREE.BoxGeometry(border, h, frameD), frameMat);
    left.position.x = -w / 2 + border / 2;
    const right = new THREE.Mesh(new THREE.BoxGeometry(border, h, frameD), frameMat);
    right.position.x = w / 2 - border / 2;
    wg.add(top, bot, left, right);

    for (let i = 1; i <= mullions; i++) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.036, h - border, frameD * 0.78), frameMat);
      m.position.x = -w / 2 + (w / (mullions + 1)) * i;
      wg.add(m);
    }

    group.add(wg);
  }

  /** Layered tropical architectural tree (multi-branch canopy, not a plain sphere) */
  function addTropicalTree(x: number, z: number, scale = 1) {
    const tg = new THREE.Group();
    tg.position.set(x, 0.36, z);

    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055 * scale, 0.105 * scale, 1.2 * scale, 8),
      darkWoodMat
    );
    trunk.position.y = 0.6 * scale;
    trunk.castShadow = true;
    tg.add(trunk);

    // Branch splits
    const b1 = new THREE.Mesh(new THREE.CylinderGeometry(0.03 * scale, 0.05 * scale, 0.55 * scale, 6), darkWoodMat);
    b1.position.set(0.16 * scale, 1.15 * scale, 0.06 * scale);
    b1.rotation.z = -0.5;
    tg.add(b1);

    const puffs: [number, number, number, number, THREE.Material][] = [
      [0, 1.38, 0, 0.54, foliageDarkMat],
      [0.34, 1.52, 0.18, 0.42, foliageMidMat],
      [-0.32, 1.46, -0.15, 0.4, foliageMidMat],
      [0.08, 1.72, -0.16, 0.36, foliageLightMat],
      [-0.14, 1.66, 0.24, 0.32, foliageLightMat],
    ];
    for (const [px, py, pz, pr, mat] of puffs) {
      const c = new THREE.Mesh(new THREE.IcosahedronGeometry(pr * scale, 1), mat);
      c.position.set(px * scale, py * scale, pz * scale);
      c.scale.set(1.22, 0.78, 1.18);
      c.castShadow = true;
      c.receiveShadow = true;
      tg.add(c);
    }
    group.add(tg);
  }

  function addBollard(x: number, z: number) {
    addBox(0.08, 0.34, 0.08, frameMat, x, 0.53, z);
    addBox(0.07, 0.07, 0.07, ledStripMat, x, 0.73, z, false, false);
  }

  function addPlanterHedge(w: number, x: number, z: number) {
    addBox(w, 0.24, 0.32, stoneMat, x, 0.48, z);
    const count = Math.max(2, Math.round(w / 0.35));
    for (let i = 0; i < count; i++) {
      const px = x - w / 2 + (w / count) * (i + 0.5);
      const bush = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.18, 1),
        i % 2 === 0 ? foliageMidMat : foliageLightMat
      );
      bush.position.set(px, 0.68, z);
      bush.scale.set(1.15, 0.8, 1.05);
      bush.castShadow = true;
      group.add(bush);
    }
  }

  // 1. ARCHITECTURAL BASE PLINTH & SITE WORK
  addBox(lotW + 0.62, 0.1, lotD + 0.62, plinthTrimMat, 0, 0.05, 0, false, true);
  addBox(lotW + 0.48, 0.24, lotD + 0.48, plinthMat, 0, 0.22, 0, false, true);
  addBox(lotW + 0.1, 0.06, lotD + 0.1, grassMat, 0, 0.36, 0, false, true);

  // Clean perimeter garden walls with warm coping cap
  addBox(lotW + 0.12, 0.62, 0.14, warmAccentMat, 0, 0.68, -lotD / 2, true, true);
  addBox(lotW + 0.18, 0.06, 0.2, stoneMat, 0, 1.01, -lotD / 2, true, true);
  addBox(0.14, 0.5, lotD * 0.74, warmAccentMat, -lotW / 2, 0.62, -lotD * 0.13, true, true);

  // Footprint dimensions
  const footprintFactor = clamp(Math.sqrt(lb / stories) / 8.7, 0.74, 1.24);
  const houseW = clamp(4.7 * footprintFactor, 3.4, lotW - 1.4);
  const houseD = clamp(4.0 * footprintFactor, 3.0, lotD - 2.35);
  const houseZ = -lotD * 0.11;
  const houseX = tier === "luxury" ? -0.36 : -0.22;

  // Paver carport driveway on front-right
  const driveW = tier === "luxury" ? 2.75 : tier === "family" ? 2.2 : 1.85;
  const driveD = lotD * 0.46;
  const driveX = lotW / 2 - driveW / 2 - 0.28;
  const driveZ = lotD / 2 - driveD / 2 - 0.12;
  addBox(driveW, 0.07, driveD, paverMat, driveX, 0.39, driveZ, false, true);

  // Stepping stone path to entry
  const walkX = houseX - houseW * 0.06;
  for (let i = 0; i < 4; i++) {
    addBox(0.86, 0.05, 0.36, plinthMat, walkX, 0.4, houseZ + houseD / 2 + 0.62 + i * 0.54, false, true);
  }

  // Raised stepped terrace podium
  addBox(houseW + 0.56, 0.18, houseD + 0.62, stoneMat, houseX, 0.46, houseZ + 0.08, true, true);
  addBox(houseW + 0.24, 0.12, houseD + 0.34, plinthMat, houseX, 0.58, houseZ + 0.05, true, true);

  const floor1Base = 0.64;
  const floor1H = tier === "luxury" ? 1.88 : 1.68;
  const frontZ = houseZ + houseD / 2;

  // 2. GROUND FLOOR ARCHITECTURAL MASSING
  addBox(houseW, floor1H, houseD, plasterMat, houseX, floor1Base + floor1H / 2, houseZ);

  // Sculpted stone accent feature wing on front-left
  const wingW = houseW * 0.35;
  addBox(
    wingW,
    floor1H + 0.08,
    houseD * 0.46,
    stoneMat,
    houseX - houseW / 2 + wingW / 2 - 0.1,
    floor1Base + floor1H / 2 + 0.02,
    houseZ + houseD * 0.3
  );

  // Recessed timber pivot entrance door + handle + warm soffit LED
  const doorX = houseX - houseW * 0.04;
  addBox(0.92, 1.38, 0.14, frameMat, doorX, floor1Base + 0.69, frontZ + 0.01);
  addBox(0.8, 1.28, 0.16, darkWoodMat, doorX, floor1Base + 0.66, frontZ + 0.03);
  addBox(0.03, 0.52, 0.05, chromeMat, doorX + 0.28, floor1Base + 0.68, frontZ + 0.13);

  // Entry canopy with warm recessed LED strip underneath
  addBox(1.75, 0.11, 0.92, roofMat, doorX, floor1Base + 1.48, frontZ + 0.42);
  addBox(1.62, 0.04, 0.82, woodMat, doorX, floor1Base + 1.41, frontZ + 0.4);
  addBox(1.25, 0.025, 0.05, ledStripMat, doorX, floor1Base + 1.385, frontZ + 0.62, false, false);

  // Ground floor recessed architectural windows
  const mainWinW = clamp(houseW * 0.4, 1.25, 2.45);
  addArchitecturalWindow(
    mainWinW,
    floor1H * 0.72,
    houseX + houseW * 0.25,
    floor1Base + floor1H * 0.5,
    frontZ + 0.01,
    0,
    tier === "luxury" ? 2 : 1
  );
  addArchitecturalWindow(
    houseD * 0.48,
    floor1H * 0.64,
    houseX + houseW / 2 + 0.01,
    floor1Base + floor1H * 0.5,
    houseZ + 0.12,
    Math.PI / 2,
    1
  );

  // Front planter box under main window
  addPlanterHedge(mainWinW * 0.95, houseX + houseW * 0.25, frontZ + 0.34);

  // Warm porch & living room glow light
  const porchLight = new THREE.PointLight(0xffb566, isDusk ? 3.8 : 0.4, 8.5, 1.5);
  porchLight.position.set(doorX + 0.35, floor1Base + 1.3, frontZ + 1.0);
  group.add(porchLight);

  // 3. STORIES, ROOFING, & TIER-SPECIFIC DETAILS
  if (stories === 1) {
    const roofY = floor1Base + floor1H;
    // Layered timber soffit & warm LED eave strip
    addBox(houseW + 0.82, 0.13, houseD + 0.86, woodMat, houseX, roofY + 0.06, houseZ);
    addBox(houseW * 0.75, 0.03, 0.04, ledStripMat, houseX + 0.1, roofY - 0.01, frontZ + 0.34, false, false);

    // Sculpted modern tropical pitched roof (front & back dual pitch with ridge cap!)
    const pitchH = 0.72;
    const halfD = (houseD + 1.15) / 2;
    const slopeLen = Math.sqrt(halfD * halfD + pitchH * pitchH);
    const slopeAngle = Math.atan2(pitchH, halfD);

    const frontSlope = new THREE.Mesh(new THREE.BoxGeometry(houseW + 1.05, 0.14, slopeLen + 0.12), roofMat);
    frontSlope.position.set(houseX, roofY + pitchH / 2 + 0.16, houseZ + halfD / 2);
    frontSlope.rotation.x = slopeAngle;
    frontSlope.castShadow = true;
    frontSlope.receiveShadow = true;
    group.add(frontSlope);

    const backSlope = new THREE.Mesh(new THREE.BoxGeometry(houseW + 1.05, 0.14, slopeLen + 0.12), roofMat);
    backSlope.position.set(houseX, roofY + pitchH / 2 + 0.16, houseZ - halfD / 2);
    backSlope.rotation.x = -slopeAngle;
    backSlope.castShadow = true;
    backSlope.receiveShadow = true;
    group.add(backSlope);

    // Ridge beam cap
    addBox(houseW + 1.08, 0.12, 0.18, frameMat, houseX, roofY + pitchH + 0.21, houseZ);

    // Gable triangular side infills (left & right)
    const gableShape = new THREE.Shape();
    gableShape.moveTo(-houseD / 2 - 0.02, 0);
    gableShape.lineTo(houseD / 2 + 0.02, 0);
    gableShape.lineTo(0, pitchH + 0.04);
    gableShape.closePath();
    const gableGeo = new THREE.ExtrudeGeometry(gableShape, { depth: houseW - 0.04, bevelEnabled: false });
    gableGeo.rotateY(Math.PI / 2);
    gableGeo.translate(houseX - (houseW - 0.04) / 2, roofY + 0.12, houseZ);
    const gableMesh = new THREE.Mesh(gableGeo, warmAccentMat);
    gableMesh.castShadow = true;
    gableMesh.receiveShadow = true;
    group.add(gableMesh);

    // Terracotta accent cornice bar
    addBox(houseW * 0.45, 0.09, 0.14, terracottaMat, houseX - houseW * 0.22, roofY + 0.12, frontZ + 0.44);

    // Sleek steel & teak carport pergola
    const pergW = driveW * 0.94;
    const pergX = houseX + houseW / 2 + pergW / 2 - 0.12;
    addBox(0.11, floor1H, 0.11, frameMat, pergX + pergW / 2 - 0.12, floor1Base + floor1H / 2, frontZ - 0.15);
    addBox(0.11, floor1H, 0.11, frameMat, pergX + pergW / 2 - 0.12, floor1Base + floor1H / 2, houseZ - houseD * 0.34);
    addBox(pergW, 0.1, houseD * 0.86, frameMat, pergX, roofY - 0.04, houseZ + 0.05);
    for (let i = -3; i <= 3; i++) {
      addBox(pergW - 0.16, 0.05, 0.09, woodMat, pergX, roofY - 0.06, houseZ + 0.05 + i * 0.36);
    }
  } else {
    // 2-STORY CONTEMPORARY / LUXURY VILLA
    const floor2Base = floor1Base + floor1H;
    const floor2H = tier === "luxury" ? 1.76 : 1.56;

    // Dramatic cantilevered concrete deck slab between floors + recessed warm LED under-glow!
    addBox(houseW + 0.78, 0.16, houseD + 0.96, warmAccentMat, houseX + 0.18, floor2Base + 0.08, houseZ + 0.22);
    addBox(houseW * 0.85, 0.03, 0.04, ledStripMat, houseX + 0.18, floor2Base - 0.01, frontZ + 0.58, false, false);

    // Cantilevered upper floor volume
    const upW = houseW * (tier === "luxury" ? 0.98 : 0.88);
    const upD = houseD * 0.88;
    const upX = houseX + (tier === "luxury" ? 0.32 : 0.24);
    const upZ = houseZ - 0.02;
    addBox(upW, floor2H, upD, plasterMat, upX, floor2Base + 0.16 + floor2H / 2, upZ);

    // Architectural teak vertical louver screen on upper facade
    const louverCount = tier === "luxury" ? 10 : 8;
    const louverStart = upX - upW * 0.44;
    const louverSpan = upW * 0.33;
    for (let i = 0; i < louverCount; i++) {
      const lx = louverStart + (louverSpan / Math.max(louverCount - 1, 1)) * i;
      addBox(0.055, floor2H * 0.88, 0.15, woodMat, lx, floor2Base + 0.18 + floor2H / 2, upZ + upD / 2 + 0.08);
    }

    // Upper floor recessed panoramic windows
    const upWinW = clamp(upW * 0.48, 1.4, 2.75);
    addArchitecturalWindow(
      upWinW,
      floor2H * 0.74,
      upX + upW * 0.19,
      floor2Base + 0.16 + floor2H * 0.5,
      upZ + upD / 2 + 0.01,
      0,
      kt >= 4 ? 2 : 1
    );
    addArchitecturalWindow(
      upD * 0.52,
      floor2H * 0.66,
      upX + upW / 2 + 0.01,
      floor2Base + 0.16 + floor2H * 0.5,
      upZ,
      Math.PI / 2,
      1
    );

    // Frameless glass balcony balustrade with sleek dark top handrail
    const balZ = frontZ + 0.62;
    const balW = houseW * 0.58;
    const balX = houseX + houseW * 0.2;
    addBox(balW, 0.52, 0.04, railingGlassMat, balX, floor2Base + 0.42, balZ, false, false);
    addBox(balW + 0.08, 0.045, 0.06, frameMat, balX, floor2Base + 0.69, balZ);

    // Modern tropical cantilevered floating roof + wood soffit + warm recessed LEDs
    const roof2Y = floor2Base + 0.16 + floor2H;
    addBox(upW + 0.92, 0.12, upD + 1.0, woodMat, upX, roof2Y + 0.06, upZ + 0.06);
    addBox(upW * 0.8, 0.025, 0.04, ledStripMat, upX, roof2Y - 0.01, upZ + upD / 2 + 0.44, false, false);

    const topRoof = new THREE.Mesh(new THREE.BoxGeometry(upW + 1.18, 0.16, upD + 1.24), roofMat);
    topRoof.position.set(upX, roof2Y + 0.28, upZ + 0.04);
    topRoof.rotation.x = 0.085;
    topRoof.castShadow = true;
    topRoof.receiveShadow = true;
    group.add(topRoof);

    // Terracotta architectural accent fascia
    addBox(upW * 0.36, 0.085, 0.16, terracottaMat, upX - upW * 0.28, roof2Y + 0.13, upZ + upD / 2 + 0.52);

    // Upper floor warm glow spill
    const upLight = new THREE.PointLight(0xffb86b, isDusk ? 2.8 : 0.15, 7.5, 1.5);
    upLight.position.set(upX + 0.3, floor2Base + floor2H * 0.62, upZ + upD / 2 + 0.95);
    group.add(upLight);

    // Luxury Tier Exclusive: Infinity Plunge Pool + Timber Sundeck + Poolside Loungers!
    if (tier === "luxury") {
      const deckW = lotW * 0.48;
      const deckD = 2.18;
      const deckX = -lotW * 0.2;
      const deckZ = lotD / 2 - deckD / 2 - 0.26;

      addBox(deckW, 0.1, deckD, woodMat, deckX, 0.41, deckZ, false, true);
      const poolW = deckW - 0.52;
      const poolD = deckD - 0.52;
      addBox(poolW + 0.18, 0.12, poolD + 0.18, plinthMat, deckX, 0.43, deckZ, false, true);

      const waterMat = new THREE.MeshPhysicalMaterial({
        color: isDusk ? 0x1a8ba8 : 0x38b4cf,
        emissive: isDusk ? 0x0f627a : 0x0b3440,
        emissiveIntensity: isDusk ? 0.95 : 0.14,
        roughness: 0.06,
        metalness: 0.12,
        clearcoat: 1.0,
        clearcoatRoughness: 0.05,
      });
      waterMesh = new THREE.Mesh(new THREE.BoxGeometry(poolW, 0.08, poolD), waterMat);
      waterMesh.position.set(deckX, 0.47, deckZ);
      waterMesh.receiveShadow = true;
      group.add(waterMesh);

      // Two sleek poolside loungers on timber deck edge
      for (const offset of [-0.42, 0.42]) {
        addBox(0.32, 0.08, 0.72, warmAccentMat, deckX + poolW / 2 + 0.12, 0.52, deckZ + offset);
      }

      const poolLight = new THREE.PointLight(0x52d6f4, isDusk ? 2.2 : 0.0, 5.8, 1.7);
      poolLight.position.set(deckX, 0.9, deckZ);
      group.add(poolLight);
    }
  }

  // 4. LUSH LAYERED TROPICAL TREES & ARCHITECTURAL GARDEN BOLLARDS
  addTropicalTree(-lotW / 2 + 0.76, -lotD / 2 + 0.82, tier === "luxury" ? 1.18 : 0.96);
  addTropicalTree(lotW / 2 - 0.78, -lotD / 2 + 0.92, 0.9);
  if (tier !== "compact") {
    addTropicalTree(-lotW / 2 + 0.86, lotD / 2 - 0.92, 0.82);
  }
  addPlanterHedge(1.1, houseX - houseW / 2 - 0.18, frontZ + 0.15);

  addBollard(walkX - 0.62, frontZ + 0.82);
  addBollard(walkX - 0.62, frontZ + 1.95);
  addBollard(driveX + driveW / 2 - 0.08, driveZ + driveD / 2 - 0.14);

  group.position.y = -0.35;
  return { group, waterMesh };
}

export default function House3D({ language, specs, result }: House3DProps) {
  const isEnglish = language === "en";
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [lighting, setLighting] = useState<LightingMode>("day");
  const [cameraView, setCameraView] = useState<CameraView>("iso");
  const [autoRotate, setAutoRotate] = useState(true);
  const [webglError, setWebglError] = useState(false);

  const tierInfo = useMemo(() => getTier(specs), [specs]);

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const houseWrapperRef = useRef<THREE.Group | null>(null);
  const waterMeshRef = useRef<THREE.Mesh | null>(null);
  const sunLightRef = useRef<THREE.DirectionalLight | null>(null);
  const hemiLightRef = useRef<THREE.HemisphereLight | null>(null);
  const fillLightRef = useRef<THREE.DirectionalLight | null>(null);
  const texturesRef = useRef<ReturnType<typeof createArchitecturalTextures> | null>(null);
  const glbCacheRef = useRef<Map<string, THREE.Group | null>>(new Map());
  const targetCamPosRef = useRef<THREE.Vector3 | null>(null);
  const targetLookAtRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 1.25, 0));
  const morphProgressRef = useRef<number>(1);

  // 1. Initialize WebGL renderer, RoomEnvironment IBL reflections, lights, ground shadow plane, and loop ONCE
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch {
      setWebglError(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.84;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    // Subtle Studio IBL Environment reflections (balanced so plaster never blows out)
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.42;
    roomEnv.dispose();
    pmrem.dispose();

    texturesRef.current = createArchitecturalTextures();

    const camera = new THREE.PerspectiveCamera(
      34,
      Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1),
      0.1,
      120
    );
    camera.position.set(11.8, 8.2, 12.2);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0, 1.25, 0);
    controls.minDistance = 6.5;
    controls.maxDistance = 24;
    controls.maxPolarAngle = Math.PI / 2 - 0.06;
    controls.minPolarAngle = 0.2;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.65;
    controlsRef.current = controls;

    const onControlStart = () => {
      targetCamPosRef.current = null;
    };
    controls.addEventListener("start", onControlStart);

    // Soft studio shadow receiver disc
    const groundGeo = new THREE.CircleGeometry(26, 48);
    const groundMat = new THREE.ShadowMaterial({ opacity: 0.24 });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.36;
    ground.receiveShadow = true;
    scene.add(ground);

    // Balanced three-point architectural lighting rig (rich shadows, no overexposure)
    const hemiLight = new THREE.HemisphereLight(0xfff5e8, 0x6f5e52, 0.48);
    scene.add(hemiLight);
    hemiLightRef.current = hemiLight;

    const sunLight = new THREE.DirectionalLight(0xffebd2, 1.45);
    sunLight.position.set(12, 17, 11);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 2;
    sunLight.shadow.camera.far = 44;
    const d = 11.5;
    sunLight.shadow.camera.left = -d;
    sunLight.shadow.camera.right = d;
    sunLight.shadow.camera.top = d;
    sunLight.shadow.camera.bottom = -d;
    sunLight.shadow.bias = -0.0004;
    scene.add(sunLight);
    sunLightRef.current = sunLight;

    const fillLight = new THREE.DirectionalLight(0xb8d1ec, 0.32);
    fillLight.position.set(-11, 8, -9);
    scene.add(fillLight);
    fillLightRef.current = fillLight;

    const wrapper = new THREE.Group();
    scene.add(wrapper);
    houseWrapperRef.current = wrapper;

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(container);

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;

      if (morphProgressRef.current < 1) {
        morphProgressRef.current = Math.min(1, morphProgressRef.current + dt * 4.0);
        const ease = 1 - Math.pow(1 - morphProgressRef.current, 3);
        const s = 0.93 + 0.07 * ease;
        wrapper.scale.set(s, s, s);
      }

      if (waterMeshRef.current) {
        waterMeshRef.current.position.y = 0.465 + Math.sin(t * 2.3) * 0.011;
      }

      if (targetCamPosRef.current) {
        camera.position.lerp(targetCamPosRef.current, Math.min(1, dt * 5.5));
        controls.target.lerp(targetLookAtRef.current, Math.min(1, dt * 5.5));
        if (camera.position.distanceTo(targetCamPosRef.current) < 0.06) {
          targetCamPosRef.current = null;
        }
      }

      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener("start", onControlStart);
      controls.dispose();
      envRT.dispose();
      if (texturesRef.current) {
        Object.values(texturesRef.current).forEach((tx) => tx.dispose());
      }
      renderer.dispose();
    };
  }, []);

  // 2. Sync auto-rotate
  useEffect(() => {
    if (controlsRef.current) controlsRef.current.autoRotate = autoRotate;
  }, [autoRotate]);

  // 3. Sync Day vs Dusk lighting
  useEffect(() => {
    const isDusk = lighting === "dusk";
    if (sceneRef.current) {
      sceneRef.current.environmentIntensity = isDusk ? 0.22 : 0.42;
    }
    if (sunLightRef.current) {
      sunLightRef.current.color.setHex(isDusk ? 0xff9458 : 0xffebd2);
      sunLightRef.current.intensity = isDusk ? 0.65 : 1.45;
      sunLightRef.current.position.set(isDusk ? -11 : 12, isDusk ? 7 : 17, isDusk ? 9 : 11);
    }
    if (hemiLightRef.current) {
      hemiLightRef.current.color.setHex(isDusk ? 0x4b6396 : 0xfff5e8);
      hemiLightRef.current.groundColor.setHex(isDusk ? 0x20191d : 0x6f5e52);
      hemiLightRef.current.intensity = isDusk ? 0.35 : 0.48;
    }
    if (fillLightRef.current) {
      fillLightRef.current.color.setHex(isDusk ? 0x3c5892 : 0xb8d1ec);
      fillLightRef.current.intensity = isDusk ? 0.28 : 0.32;
    }
  }, [lighting]);

  // 4. Load custom .glb asset from /public/models/ if present, otherwise render upgraded procedural PBR architecture
  useEffect(() => {
    const wrapper = houseWrapperRef.current;
    const textures = texturesRef.current;
    if (!wrapper || !textures) return;

    let cancelled = false;

    function mountGroup(obj: THREE.Group, water: THREE.Mesh | null) {
      if (!wrapper || cancelled) return;
      while (wrapper.children.length > 0) {
        const child = wrapper.children[0];
        wrapper.remove(child);
      }
      wrapper.add(obj);
      waterMeshRef.current = water;
      morphProgressRef.current = 0;
    }

    const glbUrl = tierInfo.glbPath;
    const cached = glbCacheRef.current.get(glbUrl);

    if (cached) {
      mountGroup(cached.clone(true), null);
      return;
    }

    // Immediately show upgraded procedural PBR house so there is zero blank delay
    const proc = buildProceduralHouse(specs, lighting === "dusk", textures);
    mountGroup(proc.group, proc.waterMesh);

    // If user hasn't dropped a custom .glb yet (cached === null), skip network probe
    if (cached === null) return;

    // Auto-detect optional high-detail .glb model placed in Website/aksara/public/models/
    fetch(glbUrl, { method: "HEAD" })
      .then((res) => {
        if (!res.ok) {
          glbCacheRef.current.set(glbUrl, null);
          return;
        }
        const loader = new GLTFLoader();
        loader.load(
          glbUrl,
          (gltf) => {
            if (cancelled) return;
            const model = gltf.scene;
            const box = new THREE.Box3().setFromObject(model);
            const size = box.getSize(new THREE.Vector3());
            const maxDim = Math.max(size.x, size.y, size.z, 0.001);
            const scale = 8.4 / maxDim;
            model.scale.setScalar(scale);

            const scaledBox = new THREE.Box3().setFromObject(model);
            const center = scaledBox.getCenter(new THREE.Vector3());
            model.position.set(-center.x, -scaledBox.min.y - 0.35, -center.z);
            model.traverse((n) => {
              if (n instanceof THREE.Mesh) {
                n.castShadow = true;
                n.receiveShadow = true;
              }
            });
            glbCacheRef.current.set(glbUrl, model);
            mountGroup(model.clone(true), null);
          },
          undefined,
          () => {
            glbCacheRef.current.set(glbUrl, null);
          }
        );
      })
      .catch(() => {
        glbCacheRef.current.set(glbUrl, null);
      });

    return () => {
      cancelled = true;
    };
  }, [
    specs.luas_tanah_m2,
    specs.luas_bangunan_m2,
    specs.jumlah_kamar_tidur,
    specs.jumlah_kamar_mandi,
    tierInfo.glbPath,
    lighting,
  ]);

  function handleCameraPreset(view: CameraView) {
    setCameraView(view);
    if (view === "iso") {
      targetCamPosRef.current = new THREE.Vector3(11.8, 8.2, 12.2);
      targetLookAtRef.current = new THREE.Vector3(0, 1.25, 0);
    } else if (view === "front") {
      targetCamPosRef.current = new THREE.Vector3(0.4, 3.6, 14.0);
      targetLookAtRef.current = new THREE.Vector3(0, 1.35, 0);
    } else {
      targetCamPosRef.current = new THREE.Vector3(0.2, 16.8, 4.8);
      targetLookAtRef.current = new THREE.Vector3(0, 0.5, 0);
    }
  }

  const isDusk = lighting === "dusk";

  return (
    <div
      className={`relative flex h-[430px] w-full flex-col overflow-hidden rounded-[2.25rem] border transition-colors duration-700 sm:h-[510px] lg:h-[580px] ${
        isDusk
          ? "border-white/15 bg-gradient-to-b from-[#111829] via-[#1A2133] to-[#261C1F]"
          : "border-ink/10 bg-gradient-to-b from-[#DFD5CA] via-[#EAE2D9] to-[#D6C9BC]"
      }`}
    >
      <div
        aria-hidden
        className={`pointer-events-none absolute inset-0 transition-opacity duration-700 ${
          isDusk
            ? "bg-[radial-gradient(circle_at_50%_40%,rgba(233,185,157,0.14),transparent_62%)]"
            : "bg-[radial-gradient(circle_at_50%_35%,rgba(255,252,247,0.5),transparent_65%)]"
        }`}
      />

      {!webglError ? (
        <div
          ref={mountRef}
          className="relative z-10 h-full w-full cursor-grab active:cursor-grabbing"
          aria-label={
            isEnglish
              ? "Interactive 3D architectural illustration of the Malang house"
              : "Ilustrasi arsitektur 3D rumah Kota Malang"
          }
        />
      ) : (
        <div className="relative z-10 flex h-full w-full items-center justify-center p-8 text-center">
          <p className="text-sm text-ink/70">
            {isEnglish
              ? "3D preview requires WebGL support in your browser."
              : "Pratinjau 3D membutuhkan dukungan WebGL pada browser."}
          </p>
        </div>
      )}

      {/* TOP HUD */}
      <div className="pointer-events-none absolute inset-x-4 top-4 z-20 flex flex-wrap items-start justify-between gap-2 sm:inset-x-5 sm:top-5">
        <div className="flex flex-col gap-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-medium backdrop-blur-md ${
                isDusk ? "bg-white/15 text-white" : "bg-ink text-white"
              }`}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-peach" />
              {isEnglish ? "Property Preview" : "Ilustrasi Properti"}
            </span>
            <span
              className={`rounded-full px-3 py-1 text-[11px] font-medium backdrop-blur-md ${
                isDusk
                  ? "border border-white/15 bg-black/25 text-peach"
                  : "border border-ink/10 bg-white/80 text-ink"
              }`}
            >
              {isEnglish ? tierInfo.labelEn : tierInfo.labelId}
            </span>
          </div>

          <div
            className={`inline-flex w-fit flex-wrap items-center gap-x-2 gap-y-0.5 rounded-2xl px-3 py-1.5 text-[11px] backdrop-blur-md ${
              isDusk
                ? "border border-white/10 bg-black/30 text-white/85"
                : "border border-ink/10 bg-white/75 text-ink/80"
            }`}
          >
            <strong className="font-medium">
              {specs.kelurahan || "Mojolangu"}, {specs.kecamatan || "Lowokwaru"}
            </strong>
            <span className="opacity-40">·</span>
            <span>
              LT {specs.luas_tanah_m2 || 120} m² / LB {specs.luas_bangunan_m2 || 90} m²
            </span>
            <span className="opacity-40">·</span>
            <span>
              {specs.jumlah_kamar_tidur || 3} KT · {specs.jumlah_kamar_mandi || 2} KM
            </span>
          </div>
        </div>

        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          <div
            className={`flex items-center rounded-full p-0.5 text-[11px] backdrop-blur-md ${
              isDusk
                ? "border border-white/15 bg-black/35 text-white/80"
                : "border border-ink/10 bg-white/80 text-ink/75"
            }`}
          >
            {(
              [
                ["iso", isEnglish ? "Iso" : "Isometrik"],
                ["front", isEnglish ? "Front" : "Fasad"],
                ["top", isEnglish ? "Top" : "Atas"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => handleCameraPreset(key)}
                className={`rounded-full px-2.5 py-1 transition ${
                  cameraView === key
                    ? isDusk
                      ? "bg-peach font-medium text-ink"
                      : "bg-ink font-medium text-white"
                    : "hover:opacity-100"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setLighting(isDusk ? "day" : "dusk")}
            className={`rounded-full px-3 py-1.5 text-[11px] font-medium backdrop-blur-md transition ${
              isDusk
                ? "border border-peach/40 bg-peach/20 text-peach hover:bg-peach hover:text-ink"
                : "border border-ink/15 bg-white/85 text-ink hover:bg-ink hover:text-white"
            }`}
          >
            {isDusk
              ? isEnglish
                ? "Dusk"
                : "Senja"
              : isEnglish
              ? "Daylight"
              : "Siang"}
          </button>

          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            aria-pressed={autoRotate}
            className={`rounded-full px-2.5 py-1.5 text-[11px] font-medium backdrop-blur-md transition ${
              autoRotate
                ? isDusk
                  ? "bg-white/20 text-white"
                  : "bg-clay text-white"
                : isDusk
                ? "border border-white/15 bg-black/25 text-white/65"
                : "border border-ink/15 bg-white/75 text-ink/65"
            }`}
          >
            360°
          </button>
        </div>
      </div>

      {/* BOTTOM HUD */}
      <div className="pointer-events-none absolute inset-x-4 bottom-4 z-20 flex flex-wrap items-end justify-between gap-3 sm:inset-x-5 sm:bottom-5">
        {result ? (
          <div
            className={`pointer-events-auto rounded-2xl px-4 py-3 shadow-lg backdrop-blur-md ${
              isDusk
                ? "border border-white/15 bg-ink/85 text-white"
                : "border border-ink/10 bg-white/90 text-ink"
            }`}
          >
            <p className={`text-[10px] uppercase tracking-wider ${isDusk ? "text-peach" : "text-ink/55"}`}>
              {isEnglish ? "Estimated Asking Price" : "Estimasi Harga Penawaran"}
            </p>
            <p className="font-display text-2xl font-medium leading-tight sm:text-3xl">
              {formatIDR(result.estimasi_harga)}
            </p>
            {result.price_range && (
              <p className={`mt-0.5 text-[11px] ${isDusk ? "text-white/75" : "text-ink/65"}`}>
                {formatShortIDR(result.price_range.low_rp, language)} –{" "}
                {formatShortIDR(result.price_range.high_rp, language)}
              </p>
            )}
          </div>
        ) : (
          <div
            className={`rounded-2xl px-3.5 py-2 text-[11px] backdrop-blur-md ${
              isDusk
                ? "border border-white/10 bg-black/30 text-white/80"
                : "border border-ink/10 bg-white/75 text-ink/75"
            }`}
          >
            {isEnglish
              ? "Illustrative model adapts to your land, building & room inputs."
              : "Ilustrasi menyesuaikan ukuran tanah, bangunan & kamar."}
          </div>
        )}

        <span
          className={`rounded-full px-3 py-1 text-[10px] tracking-wide backdrop-blur-md ${
            isDusk
              ? "border border-white/10 bg-black/30 text-white/65"
              : "border border-ink/10 bg-white/75 text-ink/60"
          }`}
        >
          {isEnglish ? "Drag to rotate · Scroll to zoom" : "Geser untuk putar · Scroll untuk zoom"}
        </span>
      </div>
    </div>
  );
}
