// Ternary Bonsai (PrismML): a built-in family group of its own in the Models screen. Bonsai 2.5 and Bonsai 2 are one display
// group ("Ternary Bonsai") because they are one model line; each size is a packing (PTQ1_0 / Q2_0) and the edition says which
// release it came from. The group is picture-capable (the installer fetches the paired mmproj), so the composer accepts an
// attached image when the model is loaded with pictures, and the family is drawn with PrismML's own Bonsai mark, not Qwen's.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';
import { markPictures } from '../server/native-vision.mjs';

const compile = async rel => {
  const built = await build({ entryPoints: [fileURLToPath(new URL(rel, import.meta.url))], bundle: true, write: false, platform: 'node', format: 'esm', loader: { '.json': 'json' } });
  return import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
};
const catalog = await compile('../src/lib/native-catalog.ts');
const names = await compile('../src/lib/native-names.ts');
const icons = await compile('../src/lib/model-icons.ts');
const pictures = await compile('../src/lib/pictures.ts');

const size = (id, model) => ({ id, model, download_gb: 6, ram_needed_gb: 16, about: '', installed: false });
const FAMILIES = [
  { family: 'qwen', title: 'Qwen3.8-Flash-Next', images: true, about: '', sizes: [size('q2_0', 'Q2_0')] },
  { family: 'qwen36', title: 'Qwen3.6-35B-A3B', images: true, about: '', sizes: [size('qwen36-ud-q4_k_xl', 'UD-Q4_K_XL')] },
  { family: 'bonsai', title: 'Ternary Bonsai 2.5', images: true, about: 'the 2.5 release',
    sizes: [size('bonsai-2.5-ptq1_0', 'PTQ1_0'), size('bonsai-2.5-q2_0', 'Q2_0')] },
  { family: 'bonsai2', title: 'Ternary Bonsai 2', images: true, about: '',
    sizes: [size('bonsai-2-ptq1_0', 'PTQ1_0'), size('bonsai-2-q2_0', 'Q2_0')] },
];

test('Bonsai 2.5 and Bonsai 2 are one group, after Hy4, with the release as the edition', () => {
  const groups = catalog.nativeCatalogModels(FAMILIES);
  assert.equal(groups.filter(g => g.family === 'bonsai').length, 1);
  const bonsai = groups.find(g => g.family === 'bonsai');
  assert.equal(bonsai.title, 'Ternary Bonsai');
  assert.equal(bonsai.images, true);
  assert.deepEqual(bonsai.sizes.map(s => [s.sourceFamily, s.model, s.edition, s.images]), [
    ['bonsai', 'PTQ1_0', '2.5', true], ['bonsai', 'Q2_0', '2.5', true],
    ['bonsai2', 'PTQ1_0', '2', true], ['bonsai2', 'Q2_0', '2', true],
  ]);
  assert.equal(groups.at(-1).family, 'bonsai', 'listed after the built-in groups');
});

test('the version label is the release and the packing, not the Qwen ladder nickname', () => {
  const bonsai = catalog.nativeCatalogModels(FAMILIES).find(g => g.family === 'bonsai');
  const by = Object.fromEntries(bonsai.sizes.map(s => [s.id, catalog.catalogVersionLabel(s)]));
  assert.equal(by['bonsai-2.5-ptq1_0'], '2.5 · PTQ1_0');
  assert.equal(by['bonsai-2.5-q2_0'], '2.5 · Q2_0', 'Q2_0 is not called "Fastest" here');
  assert.equal(by['bonsai-2-q2_0'], '2 · Q2_0');
});

test('the Bonsai group has no KV-format choice and keeps the Qwen groups as they were', () => {
  const groups = catalog.nativeCatalogModels(FAMILIES);
  assert.equal(catalog.hasKvChoice('bonsai'), false);
  assert.equal(catalog.hasKvChoice('qwen3.8'), true);
  assert.equal(catalog.hasKvChoice('qwen3.6'), false);
  assert.deepEqual(groups.slice(0, 2).map(g => g.family), ['qwen3.8', 'qwen3.6']);
});

test('a Control without Bonsai still shows exactly the four built-in groups', () => {
  assert.deepEqual(catalog.nativeCatalogModels(FAMILIES.slice(0, 2)).map(g => g.family), ['qwen3.8', 'qwen3.6', 'edge0', 'hy4']);
  assert.deepEqual(catalog.nativeCatalogModels([]), []);
});

test('the picture capability is marked ready only when the engine has a reader, as for every family', () => {
  const marked = markPictures({ families: catalog.nativeCatalogModels(FAMILIES) }, true).families.find(f => f.family === 'bonsai');
  assert.equal(marked.imagesCapable, true);
  assert.ok(marked.sizes.every(s => s.imagesCapable && s.images));
  const noReader = markPictures({ families: catalog.nativeCatalogModels(FAMILIES) }, false).families.find(f => f.family === 'bonsai');
  assert.equal(noReader.imagesCapable, true);
  assert.ok(noReader.sizes.every(s => s.imagesCapable && !s.images));
});

test('the composer accepts a picture for a loaded Bonsai model, and says why when it cannot', () => {
  const native = (vision, images = true) => ({
    instances: [{ id: 'i', model: 'bonsai-2.5-ptq1_0', status: 'ready', vision }], defaultId: 'i',
    catalog: { families: [{ family: 'bonsai', images, sizes: [{ id: 'bonsai-2.5-ptq1_0', images }] }] },
  });
  assert.deepEqual(pictures.pictureStatus(native(true), null, null), { ok: true });
  assert.equal(pictures.pictureStatus(native(false, true), null, null).why, 'local-off');
  assert.equal(pictures.pictureStatus(native(false, false), null, null).why, 'local-cannot');
});

test('the family glyph is the Bonsai mark, never the Qwen glyph', () => {
  assert.equal(icons.modelFamilyIcon('bonsai'), 'family-bonsai');
  assert.equal(icons.modelFamilyIcon('bonsai2'), 'family-bonsai');
  assert.equal(icons.modelFamilyIcon('Ternary Bonsai 2.5'), 'family-bonsai');
  assert.equal(icons.modelFamilyIcon('qwen'), 'family-qwen');
  const sprite = readFileSync(new URL('../public/icons/sprite.svg', import.meta.url), 'utf8');
  assert.match(sprite, /id="i-family-bonsai"/);
});

test('short names carry the release ("Bonsai 2.5 PTQ1_0")', () => {
  assert.equal(names.nativeShortName('bonsai-2.5-ptq1_0'), 'Bonsai 2.5 PTQ1_0');
  assert.equal(names.nativeShortName('bonsai-2-q2_0'), 'Bonsai 2 Q2_0');
  assert.equal(names.nativeShortName('qwen36-q8_0'), 'Qwen3.6 Q8_0');
});

test('the gateway knows both Bonsai ids and the config model name', () => {
  assert.equal(looksLikeStrataModelId('bonsai-2.5-ptq1_0'), true);
  assert.equal(looksLikeStrataModelId('ternary-bonsai-2.5-ptq1_0'), true);
  assert.equal(looksLikeStrataModelId('ptq1_0'), true);
  assert.equal(looksLikeStrataModelId('gpt-4o'), false);
  assert.equal(sameModelName('bonsai-2.5-ptq1_0', 'ternary-bonsai-2.5-ptq1_0'), true);
  assert.equal(sameModelName('bonsai-2-q2_0', 'bonsai-2.5-q2_0'), false);
});
