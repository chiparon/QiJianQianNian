import * as THREE from "three";
import type { GlazeStyle } from "../../types/porcelain";

const MAP_SIZE = 512;

export function photoSurfaceGeometry(source: THREE.BufferGeometry) {
  const geometry = source.clone();
  geometry.computeVertexNormals();
  const positions = geometry.getAttribute("position");
  const normals = geometry.getAttribute("normal");
  const groups = new Map<string, THREE.Vector3>();
  const positionKeys: string[] = [];
  const vector = new THREE.Vector3();
  for (let i = 0; i < positions.count; i++) {
    const key = [positions.getX(i), positions.getY(i), positions.getZ(i)]
      .map((value) => Math.round(value * 100000)).join(",");
    positionKeys.push(key);
    let normal = groups.get(key);
    if (!normal) {
      normal = new THREE.Vector3();
      groups.set(key, normal);
    }
    normal.add(vector.fromBufferAttribute(normals, i));
  }
  groups.forEach((normal) => normal.normalize());
  for (let i = 0; i < normals.count; i++) {
    const normal = groups.get(positionKeys[i])!;
    normals.setXYZ(i, normal.x, normal.y, normal.z);
  }
  return geometry;
}

function surfaceMaps(photo: THREE.Texture, glaze: GlazeStyle) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = MAP_SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) return;
  context.drawImage(photo.image, 0, 0, MAP_SIZE, MAP_SIZE);
  const { data: rgba } = context.getImageData(0, 0, MAP_SIZE, MAP_SIZE);
  const count = MAP_SIZE * MAP_SIZE;
  const tones = new Float32Array(count);
  const roughness = new Uint8Array(count * 4);
  const relief = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) {
    const p = i * 4;
    const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
    tones[i] = (r * .2126 + g * .7152 + b * .0722) / 255;
  }

  const toneAt = (x: number, y: number) =>
    tones[Math.min(MAP_SIZE - 1, Math.max(0, y)) * MAP_SIZE + ((x + MAP_SIZE) % MAP_SIZE)];
  for (let y = 0; y < MAP_SIZE; y++) {
    for (let x = 0; x < MAP_SIZE; x++) {
      const i = y * MAP_SIZE + x;
      const pixel = i * 4;
      const warm = Math.min(rgba[pixel] - rgba[pixel + 1], rgba[pixel + 1] - rgba[pixel + 2]);
      const clay = glaze.exposedClayFoot
        ? THREE.MathUtils.smoothstep(y / MAP_SIZE, .65, .80)
          * THREE.MathUtils.smoothstep(warm, 1, 12)
          * THREE.MathUtils.smoothstep(tones[i], .34, .54)
        : 0;
      const surrounding = (toneAt(x - 3, y) + toneAt(x + 3, y)
        + toneAt(x, y - 3) + toneAt(x, y + 3)) / 4;
      const detail = THREE.MathUtils.clamp(tones[i] - surrounding, -.14, .14);
      const grain = ((Math.imul(x + 1, 73856093) ^ Math.imul(y + 1, 19349663)) & 255) / 255 - .5;
      const gloss = THREE.MathUtils.clamp(glaze.roughness * .80 + Math.abs(detail) * .38, .22, .65);
      const rough = Math.round(THREE.MathUtils.lerp(gloss, .84, clay) * 255);
      const height = Math.round((.5 + detail * .5 + grain * (.035 + clay * .10)) * 255);
      roughness[pixel] = roughness[pixel + 1] = roughness[pixel + 2] = rough;
      relief[pixel] = relief[pixel + 1] = relief[pixel + 2] = height;
      roughness[pixel + 3] = relief[pixel + 3] = 255;
    }
  }

  const makeMap = (pixels: Uint8Array<ArrayBuffer>) => {
    const map = new THREE.DataTexture(pixels, MAP_SIZE, MAP_SIZE);
    map.flipY = photo.flipY;
    map.wrapS = photo.wrapS;
    map.wrapT = photo.wrapT;
    map.generateMipmaps = true;
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.magFilter = THREE.LinearFilter;
    map.needsUpdate = true;
    return map;
  };

  return { roughness: makeMap(roughness), relief: makeMap(relief) };
}

export function createPhotoMaterial(
  source: THREE.MeshBasicMaterial,
  photo: THREE.Texture,
  glaze: GlazeStyle,
  showcase = false,
) {
  const colorMap = showcase ? photo.clone() : photo;
  colorMap.anisotropy = Math.max(photo.anisotropy, showcase ? 8 : 4);
  colorMap.needsUpdate = true;
  const maps = surfaceMaps(colorMap, glaze);
  const material = new THREE.MeshPhysicalMaterial({
    name: source.name,
    map: colorMap,
    emissiveMap: colorMap,
    emissive: 0xffffff,
    emissiveIntensity: showcase ? .14 : .30,
    metalness: 0,
    roughness: maps ? 1 : glaze.roughness,
    roughnessMap: maps?.roughness,
    bumpMap: maps?.relief,
    bumpScale: showcase ? .13 : (glaze.bumpScale ?? .32),
    ior: 1.49,
    specularIntensity: showcase ? .85 : .70,
    clearcoat: glaze.clearcoat * (showcase ? .72 : .52),
    clearcoatRoughness: showcase ? .27 : (maps ? .78 : .28),
    clearcoatRoughnessMap: showcase ? undefined : maps?.roughness,
    envMapIntensity: showcase ? .82 : .60,
    side: source.side,
    toneMapped: showcase,
  });
  material.addEventListener("dispose", () => {
    if (showcase) colorMap.dispose();
    maps?.roughness.dispose();
    maps?.relief.dispose();
  });
  return material;
}
