import type {NativeFamily,NativeSize} from './native';
import {tr} from './i18n';
import {withCustomBuilds,type CustomRow} from './custom-models';
export interface CatalogVersion extends NativeSize{sourceFamily:string;edition:string;images:boolean}
export interface CatalogModel extends Omit<NativeFamily,'sizes'>{sizes:CatalogVersion[]}
export function nativeVersionLabel(model:string){return tr(({'145B-Q3_K':'145B · Q3_K','120B-Q3_K':'120B · Q3_K',Q2_0:'Fastest',IQ2_XS:'Compact',IQ3_XXS:'Balanced',IQ3_S:'High quality',IQ1_M:'Coding','Gyro-S':'Smallest','Gyro-M':'Small memory'} as Record<string,string>)[model]??model);}
export const catalogVersionLabel=(version:CatalogVersion)=>{if(version.custom&&version.displayName)return version.displayName;
  // Ternary Bonsai: the size name is the packing (PTQ1_0 / Q2_0) and the edition is the release (2 / 2.5), so the label reads
  // "2.5 · PTQ1_0" instead of the global Q2_0 nickname ("Fastest"), which belongs to the Qwen quantization ladder.
  const bonsai=version.sourceFamily==='bonsai'||version.sourceFamily==='bonsai2';
  if(bonsai)return [tr(version.edition),version.model].filter(Boolean).join(' · ');
  const label=nativeVersionLabel(version.model);
  return [tr(version.edition),label===version.model&&version.edition?'':label].filter(Boolean).join(' · ');};
/**
 * Models whose picture files Load fetches by itself (strata_control/pictures.py): the Flash-Next GGUF families, which share the original's reader (Swift has its own file).
 * Qwen3.6 and the imported Hy4 pack keep the installer for their pictures. With these the Load of a model that is on this computer never runs the installer again just
 * because the picture files are missing.
 */
export const PICTURE_FETCH_FAMILIES = ['qwen', 'coder', 'unsloth', 'gyro', 'swift'];
export const fetchesPictures = (version: { sourceFamily?: string } | undefined, packaged: boolean | undefined) => !!version && packaged === true && PICTURE_FETCH_FAMILIES.includes(version.sourceFamily ?? '');
/** Whether a display group has a KV-format choice (the Models screen's "Context memory"): Qwen3.6-35B-A3B has none, its engine path ignores --kv and
 *  setup records no format for it, so the select is not shown there (#5919, owner's decision). Every other group keeps it, except Ternary Bonsai:
 *  setup writes no --kv for it (the engine's own cache), so a choice there would not reach the model either. */
export const hasKvChoice=(group?:string)=>group!=='qwen3.6'&&group!==ORNITH_FAMILY&&group!==BONSAI_FAMILY;
/** Qwen3.6-35B-A3B's own order: the Unsloth build, then the Strata packs (strata_control sends them in this order already; the sort keeps it when an
 *  older Control does not), the person's own builds last. Ornith-1.5-35B-A3B is a separate display group here, so it never enters this list. */
export function orderQwen36Sizes<T extends {model:string;sourceFamily?:string;custom?:boolean}>(sizes:T[]):T[]{
 const rank=(s:T)=>{if(s.custom)return 10;if(s.sourceFamily===ORNITH_FAMILY)return 2;return /^UD-Q4_K_XL$/i.test(s.model)?0:1;};
 return sizes.map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);
}
/** Ornith-1.5-35B-A3B (setup.py OWN_PATH_FAMILIES['ornith'], the Qwen3.6 engine path): a display group of its own, so its Q4_K_M..Q8_0 sizes are not listed under Qwen3.6. */
export const ORNITH_FAMILY='ornith';
/** Ternary Bonsai (setup.py OWN_PATH_FAMILIES['bonsai' / 'bonsai2']): one display group, its 2.5 and 2 sizes told apart by edition. */
export const BONSAI_FAMILY='bonsai';
const isOrnithFamily=(family:{family:string;title?:string})=>family.family===ORNITH_FAMILY||/ornith/i.test(family.title??'');
const isBonsaiFamily=(family:{family:string;title?:string})=>family.family===BONSAI_FAMILY||family.family==='bonsai2'||/ternary\s*bonsai/i.test(family.title??'');
/** Edge0 (a downloaded directory pack) and the Hy4 pack a person points Strata at are display groups of their own, with the family ids Control gives them; display groups are distinct from the engine's installation family IDs. */
export function nativeCatalogModels(families:NativeFamily[],installed?:readonly CustomRow[]|null):CatalogModel[]{
 // The person's own builds (installed rows with custom:true) are versions of their parent model, listed after the official ones.
 const official=officialCatalogModels(families);
 return official.length?withCustomBuilds(official,installed):official;
}
function officialCatalogModels(families:NativeFamily[]):CatalogModel[]{
 if(!families.length)return[];
 const groups:CatalogModel[]=[{family:'qwen3.8',title:'Qwen3.8-Flash-Next',about:'',experimental:false,images:false,sizes:[]},{family:'qwen3.6',title:'Qwen3.6-35B-A3B',about:'',experimental:false,images:false,sizes:[]},{family:'edge0',title:'Edge0',about:'',experimental:false,images:false,sizes:[]},{family:'hy4',title:'Hy4 flash',about:'',experimental:false,images:false,sizes:[]}];
 // Ornith-1.5-35B-A3B (#7134) runs on the Qwen3.6 engine path but is its own model: its sizes are a group of their own, listed after Qwen3.6 only when Control offers them (an older Control does not).
 const ornith:CatalogModel={family:ORNITH_FAMILY,title:'Ornith-1.5-35B-A3B',about:'',experimental:false,images:false,sizes:[]};
 // Ternary Bonsai: one group for both releases; each size carries its release as the edition ("2.5" / "2").
 const bonsai:CatalogModel={family:BONSAI_FAMILY,title:'Ternary Bonsai',about:'',experimental:false,images:false,sizes:[]};
 for(const family of families){
  if(family.feed){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,feed:true,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  if(isOrnithFamily(family)){ornith.images ||= family.images;ornith.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images})));continue;}
  if(isBonsaiFamily(family)){const edition=family.family==='bonsai2'?'2':'2.5';bonsai.images ||= family.images;bonsai.about ||= family.about??'';bonsai.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition,images:family.images})));continue;}
  const target=/qwen3[._-]?6|35b[-_]?a3b/i.test(family.title+' '+family.family)?groups[1]:family.family==='edge0'?groups[2]:family.family==='hy4'?groups[3]:['qwen','swift','coder','unsloth','gyro'].includes(family.family)||/qwen3[._-]?8|flash.next/i.test(family.title)?groups[0]:undefined;
  if(!target)continue;
  const edition=target===groups[0]?({swift:'Swift 1.5',coder:'Coder',unsloth:'Unsloth',gyro:'Gyro'} as Record<string,string>)[family.family]??'':'';
  target.images ||= family.images;
  target.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition,images:family.images})));
 }
 if(ornith.sizes.length)groups.splice(2,0,ornith);
 if(bonsai.sizes.length)groups.push(bonsai);
 groups[1].sizes=orderQwen36Sizes(groups[1].sizes);
 return groups;
}

/** Where the first-run model step starts: a version already on this computer and ready (the recommended one if it is among them), else the catalog's recommendation. Null when neither is in the list (the caller then keeps its own fallback). */
export function startingChoice(families:CatalogModel[],readyIds:string[],pick?:{family?:string|null;model?:string|null}|null):{family:string;size:string}|null{
 const ready=new Set(readyIds);
 const recommended=pick?.family&&pick.model?families.flatMap(f=>f.sizes.filter(s=>s.model===pick.model&&(s.sourceFamily===pick.family||f.family===pick.family)).map(s=>({family:f.family,size:s.id}))):[];
 const have=recommended.find(r=>ready.has(r.size))??families.flatMap(f=>f.sizes.filter(s=>ready.has(s.id)).map(s=>({family:f.family,size:s.id})))[0];
 return have??recommended[0]??null;
}
