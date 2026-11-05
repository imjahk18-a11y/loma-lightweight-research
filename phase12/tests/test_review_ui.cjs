// In-memory DOM simulation only. No actual human labels/exports are written.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('phase12/annotations/review.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
new vm.Script(script); // Syntax check of the actual generated UI.
const elements={},alerts=[],storage=new Map();
const ctx=new Proxy({}, {get:(target,name)=>target[name]||(()=>{}),set:(target,name,value)=>(target[name]=value,true)});
function element(id){if(!elements[id])elements[id]={value:id==='zoom'?'4':'',checked:false,textContent:'',getContext:()=>ctx,
  getBoundingClientRect:()=>({left:0,top:0,width:800,height:512}),click(){},files:[]};return elements[id];}
class Image {constructor(){this.complete=false;this.naturalWidth=0;}set src(s){this._src=s;this.complete=true;this.naturalWidth=s.includes('_uav')?256:512;if(this.onload)this.onload();}get src(){return this._src;}}
const sandbox={document:{getElementById:element,createElement:()=>element('downloadAnchor')},Image,
  localStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)},alert:s=>alerts.push(s),confirm:()=>true,
  window:{},Blob,URL,setTimeout:fn=>fn(),console};
vm.createContext(sandbox);vm.runInContext(script,sandbox);
const query=code=>vm.runInContext(code,sandbox);
assert.equal(query('Object.keys(reviews).length'),0);
query('save()');assert.equal(query('Object.keys(reviews).length'),0); // Missing human identity/declaration.
element('reviewer').value='SYNTHETIC_UI_TEST_ONLY';element('role').value='reviewer1';
element('decision').value='correct';element('visibility').value='both_visible';element('repeat').value='no';
element('reason').value='Synthetic in-memory UI unit test, not a real review';element('human').checked=true;
query('points={uav:[+task().teacher_uav_x,+task().teacher_uav_y],map:[+task().teacher_map_x,+task().teacher_map_y]};save()');
assert.equal(query('Object.keys(reviews).length'),1);
assert.equal(query('Object.values(reviews)[0].human_declaration'),true);
assert.equal(query('Object.values(reviews)[0].review_status'),'single_human_review_not_adjudicated');
query('move(1)');assert.equal(query('Object.keys(reviews).length'),1); // Navigation never creates labels.
assert.equal(element('decision').value,'');
element('decision').value='uncertain';element('visibility').value='uncertain';element('repeat').value='uncertain';
element('reason').value='Synthetic uncertain fixture';element('human').checked=true;query('save()');
assert.equal(query('Object.values(reviews).filter(r=>r.decision==="uncertain").length'),1);
query('restore([])');assert.equal(query('Object.keys(reviews).length'),0);
console.log('PASS: actual UI JavaScript syntax + in-memory load/save/human guards/navigation/Uncertain; no human files created.');
