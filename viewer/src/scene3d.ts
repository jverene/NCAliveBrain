import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RGB, activityColor, regionColor } from './colors';
import { RegionBundles } from './types';

export interface PointVisualState {
  nAlloc: number;
  positions: Float32Array; // flat xyz
  regionId: Int32Array;
  alive: Uint8Array;
  alpha: Float32Array;
  activation: Float32Array;
  cellClass?: Uint8Array;
  colorMode: string;
  pointSizeBase: number;
  visibleRegions: Set<number>;
  highlights: Map<number, number>; // 1 selected, 2 upstream, 3 downstream, 4 path/target
}

interface LineLayer {
  obj: THREE.LineSegments;
  geom: THREE.BufferGeometry;
  mat: THREE.LineBasicMaterial;
  pos: Float32Array;
  col: Float32Array;
  maxSegs: number;
}

export const HL_SELECTED = 1;
export const HL_UPSTREAM = 2;
export const HL_DOWNSTREAM = 3;
export const HL_PATH = 4;

export class Scene3D {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private container: HTMLElement;
  private ro: ResizeObserver;

  private points!: THREE.Points;
  private pointGeom!: THREE.BufferGeometry;
  private pointMat!: THREE.ShaderMaterial;
  private cap = 0;
  private count = 0;
  private posAttr!: THREE.BufferAttribute;
  private colAttr!: THREE.BufferAttribute;
  private sizeAttr!: THREE.BufferAttribute;
  private alphaAttr!: THREE.BufferAttribute;
  private hlAttr!: THREE.BufferAttribute;

  private synLayer: LineLayer;
  private geomLayer: LineLayer;
  private ghostLayer: LineLayer;
  private bundleLayer: LineLayer;
  private hlLayer: LineLayer;

  private labelGroup = new THREE.Group();
  private labelSprites: THREE.Sprite[] = [];
  private labelNamesKey = '';

  private lesionSphere: THREE.Mesh;
  readonly clipPlane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 10);
  private clipEnabled = false;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.localClippingEnabled = true;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#050911');

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    this.camera.position.set(2.1, 1.25, 2.4);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 12;

    const grid = new THREE.GridHelper(4, 20, 0x1a2b44, 0x101b2c);
    grid.position.y = -1.05;
    this.scene.add(grid);
    const axes = new THREE.AxesHelper(0.35);
    axes.position.set(-1.2, -1.04, 1.0);
    this.scene.add(axes);

    this._buildPoints();
    this.synLayer = this._makeLineLayer(90000, 0.26, true, 1);
    this.geomLayer = this._makeLineLayer(30000, 0.28, false, 0);
    this.ghostLayer = this._makeLineLayer(20000, 0.85, false, 3);
    this.bundleLayer = this._makeLineLayer(400, 0.8, false, 2);
    this.hlLayer = this._makeLineLayer(25000, 1.0, false, 8);

    this.scene.add(this.labelGroup);
    this.scene.add(this.synLayer.obj, this.geomLayer.obj, this.ghostLayer.obj, this.bundleLayer.obj, this.hlLayer.obj);

    const sphereGeo = new THREE.SphereGeometry(1, 28, 18);
    const sphereMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      wireframe: true,
      transparent: true,
      opacity: 0.35,
      depthWrite: false,
    });
    this.lesionSphere = new THREE.Mesh(sphereGeo, sphereMat);
    this.lesionSphere.visible = false;
    this.scene.add(this.lesionSphere);

    this.ro = new ResizeObserver(() => this._resize());
    this.ro.observe(container);
    this._resize();
  }

  private _resize(): void {
    const w = Math.max(50, this.container.clientWidth);
    const h = Math.max(50, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private _buildPoints(): void {
    this.pointGeom = new THREE.BufferGeometry();
    this.pointMat = new THREE.ShaderMaterial({
      uniforms: {
        uPixelRatio: { value: this.renderer.getPixelRatio() },
        uClipEnabled: { value: 0 },
        uClipPlane: { value: new THREE.Vector4(1, 0, 0, 10) },
      },
      vertexShader: `
        attribute vec3 aColor;
        attribute float aSize;
        attribute float aAlpha;
        attribute float aHighlight;
        uniform float uPixelRatio;
        varying vec3 vColor;
        varying float vAlpha;
        varying float vHighlight;
        varying vec3 vWorldPos;
        void main() {
          vColor = aColor;
          vAlpha = aAlpha;
          vHighlight = aHighlight;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vec4 mv = viewMatrix * wp;
          float sz = aSize * (aHighlight > 0.5 ? 1.65 : 1.0);
          gl_PointSize = clamp(sz * 3.0 * uPixelRatio * (2.2 / max(-mv.z, 0.05)), 1.0, 72.0);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        uniform float uClipEnabled;
        uniform vec4 uClipPlane;
        varying vec3 vColor;
        varying float vAlpha;
        varying float vHighlight;
        varying vec3 vWorldPos;
        void main() {
          if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w < 0.0) discard;
          if (vAlpha < 0.05) discard;
          vec2 c = gl_PointCoord - vec2(0.5);
          float r = length(c);
          if (r > 0.5) discard;
          vec3 col = vColor;
          if (vHighlight > 0.5) {
            if (r > 0.35) {
              if (vHighlight < 1.5) col = vec3(1.0, 0.95, 0.25);
              else if (vHighlight < 2.5) col = vec3(0.3, 1.0, 0.55);
              else if (vHighlight < 3.5) col = vec3(0.85, 0.45, 1.0);
              else col = vec3(1.0, 0.8, 0.15);
            } else {
              col = mix(col, vec3(1.0), 0.3);
            }
          }
          gl_FragColor = vec4(col, 1.0);
        }
      `,
      transparent: false,
      depthWrite: false,
      depthTest: false,
    });
    this.points = new THREE.Points(this.pointGeom, this.pointMat);
    this.points.renderOrder = 5;
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    this._ensurePointCapacity(4096);
    this.pointGeom.setDrawRange(0, 0);
  }

  private _ensurePointCapacity(n: number): void {
    if (n <= this.cap) return;
    const newCap = Math.max(n * 2, 4096);
    const alloc = (itemSize: number, arr?: Float32Array, usage = THREE.DynamicDrawUsage) => {
      const a = new THREE.BufferAttribute(new Float32Array(newCap * itemSize), itemSize);
      a.setUsage(usage);
      if (arr) (a.array as Float32Array).set(arr.subarray(0, this.count * itemSize));
      return a;
    };
    this.posAttr = alloc(3, this.posAttr?.array as Float32Array | undefined);
    this.colAttr = alloc(3, this.colAttr?.array as Float32Array | undefined);
    this.sizeAttr = alloc(1, this.sizeAttr?.array as Float32Array | undefined);
    this.alphaAttr = alloc(1, this.alphaAttr?.array as Float32Array | undefined);
    this.hlAttr = alloc(1, this.hlAttr?.array as Float32Array | undefined);
    this.pointGeom.setAttribute('position', this.posAttr);
    this.pointGeom.setAttribute('aColor', this.colAttr);
    this.pointGeom.setAttribute('aSize', this.sizeAttr);
    this.pointGeom.setAttribute('aAlpha', this.alphaAttr);
    this.pointGeom.setAttribute('aHighlight', this.hlAttr);
    this.cap = newCap;
  }

  private _makeLineLayer(maxSegs: number, opacity: number, additive: boolean, renderOrder: number): LineLayer {
    const geom = new THREE.BufferGeometry();
    const pos = new Float32Array(maxSegs * 6);
    const col = new Float32Array(maxSegs * 6);
    const posA = new THREE.BufferAttribute(pos, 3);
    const colA = new THREE.BufferAttribute(col, 3);
    posA.setUsage(THREE.DynamicDrawUsage);
    colA.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('position', posA);
    geom.setAttribute('color', colA);
    geom.setDrawRange(0, 0);
    const mat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: opacity < 1 || additive,
      opacity,
      blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: !additive,
      depthTest: renderOrder < 8,
    });
    const obj = new THREE.LineSegments(geom, mat);
    obj.frustumCulled = false;
    obj.renderOrder = renderOrder;
    return { obj, geom, mat, pos, col, maxSegs };
  }

  private _commitLineLayer(layer: LineLayer, nSegs: number): void {
    const drawSegs = Math.min(nSegs, layer.maxSegs);
    layer.geom.setDrawRange(0, drawSegs * 2);
    (layer.geom.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (layer.geom.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    layer.obj.visible = drawSegs > 0;
  }

  setPoints(s: PointVisualState): void {
    this.count = s.nAlloc;
    if (s.nAlloc <= 0) {
      this.pointGeom.setDrawRange(0, 0);
      return;
    }
    this._ensurePointCapacity(s.nAlloc);
    this.pointGeom.setDrawRange(0, s.nAlloc);
    const posArr = this.posAttr.array as Float32Array;
    const colArr = this.colAttr.array as Float32Array;
    const szArr = this.sizeAttr.array as Float32Array;
    const alArr = this.alphaAttr.array as Float32Array;
    const hlArr = this.hlAttr.array as Float32Array;

    for (let i = 0; i < s.nAlloc; i++) {
      posArr[3 * i] = s.positions[3 * i];
      posArr[3 * i + 1] = s.positions[3 * i + 1];
      posArr[3 * i + 2] = s.positions[3 * i + 2];

      const r = s.regionId[i];
      const visible = s.visibleRegions.has(r);
      const alive = s.alive[i] === 1;
      const act = s.activation[i] || 0;
      const alpha = s.alpha[i] || 0;
      let col: RGB;
      if (s.colorMode === 'cell_class') {
        const cc = s.cellClass ? s.cellClass[i] : -1;
        if (cc === 0) col = [0.98, 0.68, 0.22];
        else if (cc === 1) col = [0.2, 0.85, 0.95];
        else if (cc === 2) col = [0.35, 0.85, 0.45];
        else if (cc === 3) col = [0.65, 0.48, 0.98];
        else if (cc === 4) col = [0.98, 0.3, 0.72];
        else if (cc === 5) col = [0.55, 0.62, 0.75];
        else col = regionColor(r);
      } else if (s.colorMode === 'region') {
        col = regionColor(r);
      } else if (s.colorMode === 'alpha') {
        const k = Math.max(0, Math.min(1, alpha));
        col = [0.12 + 0.7 * k, 0.18 + 0.65 * k, 0.3 + 0.3 * (1 - k)];
      } else if (s.colorMode === 'alive') {
        col = alive ? [0.2, 0.85, 0.55] : [0.95, 0.25, 0.3];
      } else {
        col = activityColor(act);
      }

      let a = visible ? (alive ? 1.0 : 0.35) : 0.0;
      let size = s.pointSizeBase * (alive ? 1.0 : 0.7);

      const hl = s.highlights.get(i) || 0;
      if (hl > 0) {
        a = 1.0;
        size *= 1.2;
        col = [col[0] * 0.7 + 0.3, col[1] * 0.7 + 0.3, col[2] * 0.7 + 0.3];
      }
      colArr[3 * i] = col[0];
      colArr[3 * i + 1] = col[1];
      colArr[3 * i + 2] = col[2];
      szArr[i] = size;
      alArr[i] = a;
      hlArr[i] = visible || hl > 0 ? hl : 0;
    }
    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
    this.hlAttr.needsUpdate = true;
  }

  setSynapses(
    edges: number[][],
    positions: Float32Array,
    nAlloc: number,
    visibleRegions: Set<number>,
    regionId: Int32Array,
    colorMode: string,
    step: number,
    newWindowSteps = 300,
  ): void {
    let k = 0;
    const cap = this.synLayer.maxSegs;
    for (let e = 0; e < edges.length && k < cap; e++) {
      const row = edges[e];
      const s = row[0], d = row[1], w = row[2] || 0, birth = row[3] || 0;
      if (s < 0 || d < 0 || s >= nAlloc || d >= nAlloc) continue;
      if (!visibleRegions.has(regionId[s]) || !visibleRegions.has(regionId[d])) continue;
      const o = k * 6;
      this.synLayer.pos[o] = positions[3 * s];
      this.synLayer.pos[o + 1] = positions[3 * s + 1];
      this.synLayer.pos[o + 2] = positions[3 * s + 2];
      this.synLayer.pos[o + 3] = positions[3 * d];
      this.synLayer.pos[o + 4] = positions[3 * d + 1];
      this.synLayer.pos[o + 5] = positions[3 * d + 2];

      let c: RGB;
      const isNew = birth > 0 && step - birth >= 0 && step - birth < newWindowSteps;
      if (colorMode === 'recency') {
        c = isNew ? [0.95, 0.85, 0.15] : [0.16, 0.35, 0.5];
      } else if (colorMode === 'weight') {
        const m = Math.min(1, Math.abs(w) / 2.5);
        c = [0.1 + 0.4 * m, 0.2 + 0.65 * m, 0.4 + 0.5 * m];
      } else {
        // positive / negative sign with intensity by |w|
        const mag = Math.min(1, 0.25 + Math.abs(w) * 0.45);
        c = w >= 0 ? [0.12 * mag * 2, 0.85 * mag, 0.68 * mag] : [0.95 * mag, 0.25 * mag, 0.32 * mag];
      }
      const col = isNew && colorMode === 'sign' ? [Math.max(c[0], 0.7), Math.max(c[1], 0.8), c[2] * 0.5] : c;
      this.synLayer.col[o] = col[0];
      this.synLayer.col[o + 1] = col[1];
      this.synLayer.col[o + 2] = col[2];
      this.synLayer.col[o + 3] = col[0] * 0.8;
      this.synLayer.col[o + 4] = col[1] * 0.8;
      this.synLayer.col[o + 5] = col[2] * 0.8;
      k++;
    }
    this._commitLineLayer(this.synLayer, k);
    this.synLayer.obj.visible = this.synVisibleFlag && k > 0;
  }

  synVisibleFlag = true;

  setShowSynapses(show: boolean): void {
    this.synVisibleFlag = show;
    this.synLayer.obj.visible = show && (this.synLayer.geom.drawRange.count > 0);
  }

  setGeomEdges(pairs: number[][], positions: Float32Array, nAlloc: number, show: boolean): void {
    if (!show) {
      this.geomLayer.obj.visible = false;
      return;
    }
    let k = 0;
    const cap = this.geomLayer.maxSegs;
    for (const pair of pairs) {
      if (k >= cap) break;
      const s = pair[0], d = pair[1];
      if (s < 0 || d < 0 || s >= nAlloc || d >= nAlloc) continue;
      const o = k * 6;
      this.geomLayer.pos[o] = positions[3 * s];
      this.geomLayer.pos[o + 1] = positions[3 * s + 1];
      this.geomLayer.pos[o + 2] = positions[3 * s + 2];
      this.geomLayer.pos[o + 3] = positions[3 * d];
      this.geomLayer.pos[o + 4] = positions[3 * d + 1];
      this.geomLayer.pos[o + 5] = positions[3 * d + 2];
      for (let v = 0; v < 2; v++) {
        this.geomLayer.col[o + v * 3] = 0.35;
        this.geomLayer.col[o + v * 3 + 1] = 0.55;
        this.geomLayer.col[o + v * 3 + 2] = 0.95;
      }
      k++;
    }
    this._commitLineLayer(this.geomLayer, k);
  }

  setGhosts(
    ghosts: Map<number, { s: number; d: number; expiry: number; duration: number }>,
    positions: Float32Array,
    nAlloc: number,
    step: number,
    visibleRegions: Set<number>,
    regionId: Int32Array,
  ): void {
    let k = 0;
    const cap = this.ghostLayer.maxSegs;
    const keysToDelete: number[] = [];
    for (const [key, g] of ghosts.entries()) {
      if (g.expiry < step) {
        keysToDelete.push(key);
        continue;
      }
      if (k >= cap || g.s >= nAlloc || g.d >= nAlloc || g.s < 0 || g.d < 0) continue;
      if (!visibleRegions.has(regionId[g.s]) || !visibleRegions.has(regionId[g.d])) continue;
      const fade = Math.max(0.1, Math.min(1, (g.expiry - step) / Math.max(g.duration, 1)));
      const o = k * 6;
      this.ghostLayer.pos[o] = positions[3 * g.s];
      this.ghostLayer.pos[o + 1] = positions[3 * g.s + 1];
      this.ghostLayer.pos[o + 2] = positions[3 * g.s + 2];
      this.ghostLayer.pos[o + 3] = positions[3 * g.d];
      this.ghostLayer.pos[o + 4] = positions[3 * g.d + 1];
      this.ghostLayer.pos[o + 5] = positions[3 * g.d + 2];
      const mag = 0.85 * fade;
      this.ghostLayer.col[o] = 0.98 * mag;
      this.ghostLayer.col[o + 1] = 0.25 * mag;
      this.ghostLayer.col[o + 2] = 0.65 * mag;
      this.ghostLayer.col[o + 3] = 0.98 * mag;
      this.ghostLayer.col[o + 4] = 0.25 * mag;
      this.ghostLayer.col[o + 5] = 0.65 * mag;
      k++;
    }
    for (const key of keysToDelete) ghosts.delete(key);
    this._commitLineLayer(this.ghostLayer, k);
  }

  setHighlightEdges(
    groups: { edges: number[][]; color: RGB }[],
    positions: Float32Array,
    nAlloc: number,
  ): void {
    let k = 0;
    const cap = this.hlLayer.maxSegs;
    for (const g of groups) {
      for (const e of g.edges) {
        if (k >= cap) break;
        const s = e[0], d = e[1];
        if (s < 0 || d < 0 || s >= nAlloc || d >= nAlloc) continue;
        const o = k * 6;
        this.hlLayer.pos[o] = positions[3 * s];
        this.hlLayer.pos[o + 1] = positions[3 * s + 1];
        this.hlLayer.pos[o + 2] = positions[3 * s + 2];
        this.hlLayer.pos[o + 3] = positions[3 * d];
        this.hlLayer.pos[o + 4] = positions[3 * d + 1];
        this.hlLayer.pos[o + 5] = positions[3 * d + 2];
        for (let v = 0; v < 2; v++) {
          this.hlLayer.col[o + v * 3] = g.color[0];
          this.hlLayer.col[o + v * 3 + 1] = g.color[1];
          this.hlLayer.col[o + v * 3 + 2] = g.color[2];
        }
        k++;
      }
    }
    this._commitLineLayer(this.hlLayer, k);
  }

  setBundles(b: RegionBundles | null, visible: boolean, visibleRegions: Set<number>): void {
    if (!b || !visible) {
      this.bundleLayer.obj.visible = false;
      return;
    }
    const r = b.region_names.length;
    let maxC = 1;
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < r; j++) {
        if (i !== j) maxC = Math.max(maxC, b.counts[i * r + j] || 0);
      }
    }
    let k = 0;
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < r; j++) {
        if (i === j || k >= this.bundleLayer.maxSegs) continue;
        if (!visibleRegions.has(i) || !visibleRegions.has(j)) continue;
        const cnt = b.counts[i * r + j] || 0;
        if (cnt <= 0) continue;
        const ci = b.centroids[i], cj = b.centroids[j];
        const o = k * 6;
        this.bundleLayer.pos[o] = ci[0];
        this.bundleLayer.pos[o + 1] = ci[1];
        this.bundleLayer.pos[o + 2] = ci[2];
        this.bundleLayer.pos[o + 3] = cj[0];
        this.bundleLayer.pos[o + 4] = cj[1];
        this.bundleLayer.pos[o + 5] = cj[2];
        const m = Math.pow(cnt / maxC, 0.4) * 0.95;
        for (let v = 0; v < 2; v++) {
          this.bundleLayer.col[o + v * 3] = 0.25 * m + 0.1 * m;
          this.bundleLayer.col[o + v * 3 + 1] = 0.75 * m;
          this.bundleLayer.col[o + v * 3 + 2] = 0.95 * m;
        }
        k++;
      }
    }
    this._commitLineLayer(this.bundleLayer, k);
  }

  setRegionLabels(names: string[], centroids: number[][], show: boolean): void {
    const key = names.join('|');
    if (key !== this.labelNamesKey) {
      for (const sp of this.labelSprites) {
        sp.material.map?.dispose();
        sp.material.dispose();
        this.labelGroup.remove(sp);
      }
      this.labelSprites = [];
      for (const name of names) {
        const canvas = document.createElement('canvas');
        canvas.width = 256;
        canvas.height = 56;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.fillStyle = 'rgba(10, 18, 32, 0.78)';
          ctx.beginPath();
          ctx.roundRect(2, 6, 252, 44, 10);
          ctx.fill();
          ctx.strokeStyle = 'rgba(90, 140, 200, 0.5)';
          ctx.stroke();
          ctx.font = 'bold 24px sans-serif';
          ctx.fillStyle = '#d8e8ff';
          ctx.textAlign = 'center';
          ctx.fillText(name, 128, 36);
        }
        const tex = new THREE.CanvasTexture(canvas);
        const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
        const sp = new THREE.Sprite(mat);
        sp.scale.set(0.25, 0.055, 1);
        sp.renderOrder = 20;
        this.labelSprites.push(sp);
        this.labelGroup.add(sp);
      }
      this.labelNamesKey = key;
    }
    for (let i = 0; i < this.labelSprites.length; i++) {
      const sp = this.labelSprites[i];
      const c = centroids[i];
      if (c) sp.position.set(c[0] + (i % 2 === 0 ? -0.04 : 0.04), c[1] + 0.13 + (i % 3) * 0.02, c[2]);
      sp.visible = show;
    }
  }

  setLesionPreview(visible: boolean, center: number[], radius: number, showSphere: boolean): void {
    const show = visible && showSphere && center.length === 3 && radius > 0;
    this.lesionSphere.visible = show;
    if (show) {
      this.lesionSphere.position.set(center[0], center[1], center[2]);
      this.lesionSphere.scale.setScalar(radius);
    }
  }

  setClip(enabled: boolean, axis: 'x' | 'y' | 'z', keepSign: number, offset: number): void {
    this.clipEnabled = enabled;
    // Keep where keepSign * coord >= offset? Simpler explicit: plane normal n and constant c such that
    // kept side is dot(p, n) + c >= 0. If user picks axis and offset v, normal = axis * sign, and we
    // choose constant so plane sits at coordinate v on that axis:
    // For keepSign = +1 (keep x >= offset): normal=(1,0,0), c = -offset -> x - offset >= 0.
    // For keepSign = -1 (keep x <= offset): normal=(-1,0,0), c = offset -> -x + offset >= 0.
    const n = new THREE.Vector3(0, 0, 0);
    const idx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
    n.setComponent(idx, keepSign >= 0 ? 1 : -1);
    const constant = keepSign >= 0 ? -offset : offset;
    this.clipPlane.normal.copy(n);
    this.clipPlane.constant = constant;

    this.pointMat.uniforms.uClipEnabled.value = enabled ? 1 : 0;
    (this.pointMat.uniforms.uClipPlane.value as THREE.Vector4).set(n.x, n.y, n.z, constant);
    const planes = enabled ? [this.clipPlane] : [];
    for (const l of [this.synLayer, this.geomLayer, this.ghostLayer, this.bundleLayer]) {
      const had = l.mat.clippingPlanes && l.mat.clippingPlanes.length > 0;
      l.mat.clippingPlanes = planes;
      if (had !== enabled) l.mat.needsUpdate = true;
    }
  }

  pick(clientX: number, clientY: number): number | null {
    if (!this.alphaAttr || this.count === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const pos = this.posAttr.array as Float32Array;
    const al = this.alphaAttr.array as Float32Array;
    const v = new THREE.Vector3();
    let bestIdx: number | null = null;
    let bestD2 = 18 * 18;
    for (let i = 0; i < this.count; i++) {
      if (al[i] < 0.05) continue;
      v.set(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]).project(this.camera);
      const px = rect.left + (v.x * 0.5 + 0.5) * rect.width;
      const py = rect.top + (-v.y * 0.5 + 0.5) * rect.height;
      const dx = px - clientX, dy = py - clientY;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  focusOn(pos: number[]): void {
    if (pos.length === 3) this.controls.target.set(pos[0], pos[1], pos[2]);
  }

  resetCamera(): void {
    this.camera.position.set(2.1, 1.25, 2.4);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  render(): void {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
