// SPDX-License-Identifier: Apache-2.0
import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
const pi=Math.PI,clamp=T.MathUtils.clamp
let seed=151
function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
function texture(w,h,draw){
 const c=document.createElement('canvas');c.width=w;c.height=h
 draw(c.getContext('2d',{willReadFrequently:true}),w,h)
 const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.anisotropy=4;return t
}
function wood(c,w,h){
 c.fillStyle='#dbac80';c.fillRect(0,0,w,h)
 for(let i=0;i<3700;i++){
  let y=rand()*h,k=rand()*8,f=rand()*.012,a=rand()*3,b=rand()*w
  c.strokeStyle=rand()>.5?'rgba(255,236,196,.17)':'rgba(102,47,12,.09)'
  c.lineWidth=rand()**5*3+.35;c.beginPath()
  for(let x=b-700;x<b+600;x+=15)c.lineTo(x,y+Math.sin(f*x+k)*a+Math.sin(x*.007+y*.04)*6)
  c.stroke()
 }
 for(let y=124;y<h;y+=250){c.fillStyle='#6733124d';c.fillRect(0,y,w,1.3);c.fillStyle='#fff3de77';c.fillRect(0,y+1.5,w,1.2)}
}
function stitch(c,w,h){
 c.fillStyle='#80ada2';c.fillRect(0,0,w,h)
 for(let k=0;k<2;k++){
  for(let i=0;i<w;i+=3){c.fillStyle=rand()>.5?'#d8efdc44':'#09212836';c.fillRect(i,0,1,h)}
  c.translate(w,0);c.rotate(pi/2)
 }
 c.setLineDash([9,7]);c.strokeStyle='#f7ebcd';c.lineWidth=2.5;c.beginPath();c.roundRect(14,14,w-28,h-28,36);c.stroke()
}
// The window and wall form a distant, softly focused backdrop. All foreground objects are meshes.
function backdrop(night){
 return texture(2048,1024,(c,w,h)=>{
 let g=c.createLinearGradient(0,0,0,h);g.addColorStop(0,night?'#343954':'#e9ceab');g.addColorStop(1,night?'#624840':'#b38061');c.fillStyle=g;c.fillRect(0,0,w,h)
 const rect=(x,y,a,b,color,r=0)=>{c.fillStyle=color;c.beginPath();c.roundRect(x,y,a,b,r);c.fill()}
 c.save()
 g=c.createLinearGradient(0,0,0,810);g.addColorStop(0,night?'#111934':'#a6dafa');g.addColorStop(.7,night?'#345283':'#ffffee');g.addColorStop(1,night?'#b7a3a5':'#ffecbb')
 rect(0,0,900,808,g)
 for(let i=0;i<210;i++){
  const x=rand()*920, y=475+rand()*360, r=rand()*55+18
  rect(x,y,r,r,night?'#09234044':['#bad97e55','#80a95633','#faffc599'][i%3],r/2)
 }
 for(let i=0;i<50;i++){const a=rand()*20+2;rect(rand()*925,rand()*800,a,a,night?'#fff5dfbb':'#ffffffcc',a/2)}
 // Tree silhouettes in the garden, out of focus behind the window.
 for(let i=0;i<10;i++){
  let cx=rand()*760,y=575+rand()*210,r=70+rand()*200
  for(let j=0;j<65;j++){
   let u=rand()*pi*2,d=rand()*r,x=cx+Math.cos(u)*d,b=y+Math.sin(u)*d
   let radius=9+rand()*33
   rect(x,b,radius,radius,night?'#10243b88':['#a5c56780','#96b36370','#35785555','#f4ec9180','#fffac450'][j%5],radius)
  }
 }
 if(night){
  for(let i=0;i<60;i++){
   const a=rand()*9+4;rect(rand()*850,528+rand()*230,a,a,i%2?'#ffd790':'#b6f1fb',a)
  }
 }
 const frame=night?'#34354a':'#fff6df'
 for(let x of [120,490,864])rect(x,-10,48,830,frame)
 rect(0,413,880,29,frame);rect(0,799,939,55,frame)
 for(let i=0;i<4;i++){
  const x=190+i*148
  rect(x,709,78,90,night?'#3b3442':i%2?'#c2804b':'#b86948',15)
  for(let j=0;j<11;j++){
   c.fillStyle=night?'#13273a':['#458157','#609d58','#659245'][j%3]
   c.beginPath();c.ellipse(x+38+Math.sin(j)*30,700+Math.cos(j)*22,13,44,j,0,2*pi);c.fill()
  }
 }
 // Translucent curtain folds
 for(let i=0;i<5;i++){
  c.beginPath();c.moveTo(732+i*40,0);c.quadraticCurveTo(720+i*45,480,903+i*30,899)
  c.lineWidth=68;c.strokeStyle=night?'#66729535':'#fffaf0a8';c.stroke()
 }
 c.save();c.translate(1103,454);c.rotate(-.071)
 rect(-50,-60,220,235,night?'#85818c':'#fffae9');rect(-33,-45,187,178,night?'#304568':'#a6d9da')
 rect(64,-20,48,48,'#fff2ae',24)
 c.beginPath();c.moveTo(-33,80);c.lineTo(25,13);c.lineTo(89,76);c.lineTo(123,41);c.lineTo(154,90);c.lineTo(154,133);c.lineTo(-33,133);c.fillStyle=night?'#182f46':'#418985';c.fill()
 rect(26,-76,67,32,'#d2ab75bb');c.restore()
 rect(1370,0,610,940,night?'#382834':'#956244')
 for(let j=0;j<3;j++){
   let y=179+j*303
   for(let x=1400;x<1940;){
    let a=30+rand()*36,b=rand()*89+134
    rect(x,y-b,a,b,['#bc6d42','#31514a','#cea56d','#ece2c8','#526d76'][Math.floor(rand()*5)],4)
    rect(x+9,y-b+28,a-18,7,'#eed7b2aa');x+=a+5
   }
   rect(1346,y,664,44,night?'#342937':'#d09a67')
 }
 c.restore()
 // Wall garland and pool of light around each bulb.
 c.strokeStyle=night?'#392a27':'#9e7759';c.lineWidth=3
 c.beginPath()
 for(let x=850;x<2010;x+=2)c.lineTo(x,245+88*Math.sin((x-850)*.0065))
 c.stroke()
 for(let x=881;x<1970;x+=84){
  const y=245+88*Math.sin((x-850)*.0065)
  rect(x-4,y-3,8,20,'#63544c')
  rect(x-10,y+10,20,22,night?'#fffad0':'#fff9dc',10)
  if(night){
   const a=c.createRadialGradient(x,y+20,4,x,y+20,70)
   a.addColorStop(0,'#ffdd91ef');a.addColorStop(.3,'#ffb45188');a.addColorStop(1,'#ff8b3f00')
   rect(x-72,y-52,144,144,a)
  }
 }
 c.filter='blur(5px)';c.drawImage(c.canvas,0,0);c.filter='none'
 if(!night){
  c.fillStyle='#ffeabc33'
  for(let y=0;y<970;y+=133){c.beginPath();c.moveTo(900,y);c.lineTo(1390,y+218);c.lineTo(1390,y+310);c.lineTo(900,y+92);c.fill()}
  g=c.createRadialGradient(550,446,1,550,446,700);g.addColorStop(0,'#fffce68c');g.addColorStop(1,'#fff5d100');rect(0,0,w,h,g)
 }else rect(0,0,w,h,'#1f1d3538')
 })
}
export function room(canvas,tap,lightSwitch,openBook){
 const r=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'})
 r.shadowMap.enabled=true;r.shadowMap.type=T.PCFShadowMap
 const slow=/swiftshader|llvmpipe/i.test(String(r.getContext().getParameter(r.getContext().getExtension("WEBGL_debug_renderer_info")?.UNMASKED_RENDERER_WEBGL||7937)));r.shadowMap.autoUpdate=false;r.shadowMap.needsUpdate=true;
 const scene=new T.Scene(),cam=new T.PerspectiveCamera(33,1,.04,55)
 const mat=(color,roughness=.72,extra={})=>new T.MeshStandardMaterial({color,roughness,...extra})
 const basic=(color,map)=>new T.MeshBasicMaterial({color,map:map||null})
 const white=mat(0xfff9ee,.34),black=mat(0x222428,.41),steel=mat(0x9a948d,.34,{metalness:.29})
 const material=m=>m?.isMaterial?m:mat(m)
 function group(parent,x=0,y=0,z=0){let g=new T.Group();parent.add(g);g.position.set(x,y,z);return g}
 function mesh(p,geo,m,x,y,z,shadow=true){
  let o=new T.Mesh(geo,material(m));p.add(o);o.position.set(x,y,z);o.receiveShadow=true;o.castShadow=shadow;return o
 }
 const box=(p,m,x,y,z,w,h,d,a=0)=>mesh(p,a?new RoundedBoxGeometry(w,h,d,2,a):new T.BoxGeometry(w,h,d),m,x,y,z)
 const cyl=(p,m,x,y,z,top,bot,h,n=48)=>mesh(p,new T.CylinderGeometry(top,bot,h,n),m,x,y,z)
 const ball=(p,m,x,y,z,w,h,d)=>{let o=mesh(p,new T.SphereGeometry(1,20,12),m,x,y,z);o.scale.set(w,h,d);return o}
 function tube(p,m,pts,a){return mesh(p,new T.TubeGeometry(new T.CatmullRomCurve3(pts.map(q=>new T.Vector3(...q))),20,a,10,false),m,0,0,0)}
 function plane(p,m,x,y,z,w,h){return mesh(p,new T.PlaneGeometry(w,h),m,x,y,z,false)}
 const shade=texture(192,192,c=>{let g=c.createRadialGradient(96,96,2,96,96,96);g.addColorStop(0,'#2b1008d1');g.addColorStop(.5,'#2b10086c');g.addColorStop(1,'#2b100800');c.fillStyle=g;c.fillRect(0,0,192,192)})
 function ao(p,x,y,z,w,h,opacity=.72){
  const o=plane(p,new T.MeshBasicMaterial({map:shade,transparent:true,opacity,depthWrite:false}),x,y,z,w,h);o.rotation.x=-pi/2
 }
 const day=backdrop(false),dark=backdrop(true)
 const wall=plane(scene,basic(0xffffff,day),0,2.08,-5.6,16,8)
 const sky=new T.HemisphereLight(0xfff8ec,0xffd0b0,1.76),sun=new T.DirectionalLight(0xffedd0,2.15)
 sun.position.set(-4,6,-3);sun.castShadow=true
 Object.assign(sun.shadow.camera,{left:-4,right:4,top:4,bottom:-4,near:.05,far:18})
 sun.shadow.mapSize.set(slow?512:1024,slow?512:1024);sun.shadow.normalBias=.008;sun.shadow.bias=-.00045;sun.shadow.radius=4
 const front=new T.DirectionalLight(0xfff7ef,1.08);front.position.set(2,3,5)
 scene.add(sun,front,sky)
 const oak=texture(2048,1024,wood)
 const surface=mat(0xffffff,.82,{map:oak})
 box(scene,surface,0,-.102,.81,19,.2,9.23,.03)
 // Light slanting in from the left
 const streak=texture(1024,512,(c,w,h)=>{
  c.filter='blur(10px)';c.fillStyle='#fff5ca66'
  for(let i=0;i<4;i++){c.beginPath();c.moveTo(40+i*140,0);c.lineTo(158+i*140,0);c.lineTo(558+i*140,h);c.lineTo(440+i*140,h);c.fill()}
 })
 const rays=plane(scene,new T.MeshBasicMaterial({transparent:true,map:streak,depthWrite:false,opacity:.53}),-1,.001,-.38,12,6.7);rays.rotation.x=-pi/2
 const pad=group(scene,0,.007,0);pad.rotation.y=.112
 ao(pad,0,0,0,3.3,2.88,.65)
 box(pad,0x54766b,0,.017,0,2.12,.039,1.89,.017)
 plane(pad,mat(0xffffff,.92,{map:texture(768,768,stitch)}),0,.038,0,2.12,1.89).rotation.x=-pi/2
 ao(pad,.13,.04,.085,2.3,2);ao(pad,0,.041,0,1.9,1.75,.95);ao(pad,0,.042,.09,1.75,1.68,.95)
 // Base and two independent servo axes
 const base=group(scene,0,.047,0);base.rotation.y=.12
 const charcoal=mat(0x474951,.67)
 box(base,charcoal,0,.091,0,1.18,.176,1.12,.084)
 for(let x of [-.45,.45])for(let z of [-.426,.426]){
  cyl(base,black,x,.181,z,.069,.069,.009);cyl(base,steel,x,.185,z,.049,.05,.006)
  for(let a of [0,pi/2])box(base,black,x,.189,z,.052,.002,.009).rotation.y=a+.38
 }
 box(base,black,0,.083,.558,.19,.097,.01,.004)
 box(base,steel,0,.083,.564,.128,.038,.005,.002)
 box(base,black,0,.083,.567,.092,.017,.004,.002)
 cyl(base,black,0,.186,0,.483,.49,.048,64)
 cyl(base,white,0,.231,0,.473,.475,.065,64)
 const swivel=group(base,0,.255,0)
 cyl(swivel,white,0,.03,0,.431,.452,.068)
 box(swivel,white,0,.15,0,.79,.31,.52,.13)
 const neck=group(swivel,0,.22,-.023)
 const head=group(neck,0,.507,0)
 box(head,white,0,0,-.02,1.36,1.36,1.02,.137)
 box(head,mat(0xe4dcd3),0,0,.355,1.37,1.37,.14,.064)
 box(head,white,0,0,.462,1.385,1.385,.203,.098)
 box(head,black,0,0,.508,1.288,1.288,.174,.085)
 const face=texture(768,768,()=>{}),ctx=face.image.getContext('2d')
 face.generateMipmaps=false;face.minFilter=T.LinearFilter
 const screen=plane(head,basic(0xffffff,face),0,0,.596,1.303,1.303);screen.material.alphaTest=.45
 const led=basic(0xcad5cd)
 for(let s of [-1,1]){
  const side=group(head,s*.68,0,-.019);side.rotation.y=s*pi/2
  for(let j=0;j<5;j++)box(side,0xc9bdac,-.238+j*.092,.4,0,.058,.14,.01,.005).rotation.z=.21
  box(side,0xe4ded5,.209,-.04,.004,.104,.71,.02,.01)
  for(let i=0;i<8;i++)ball(side,0x746e69,.211,.23-i*.061,.015,.015,.015,.005)
  box(side,black,.022,-.375,.005,.18,.089,.015,.007)
  box(side,steel,.022,-.375,.016,.115,.023,.008)
  box(side,0xe45342,.261,-.466,.002,.073,.11,.015,.006)
  box(side,0xcac1b4,-.212,-.184,.005,.07,.361,.02,.009)
  box(head,led,s*.559,.678,-.036,.071,.018,.477,.008)
 }
 for(let x of [-.33,.33])ball(head,0x7e7770,x,.682,.169,.022,.008,.022)
 for(let i=0;i<3;i++){
   const f=box(head,mat(0xdbd6ce,.76),-.24+i*.21,.68,-.088,.092,.002,.154,.001)
   f.castShadow=false
  }
  const ring=mesh(head,new T.TorusGeometry(.036,.004,8,32),basic(0x74ffc2),0,-.541,.6,false)
 const glow=new T.PointLight(0x40ffbd,0,1.4);head.add(glow);glow.position.set(-.51,.736,0)
 for(let x of [-.38,.38])for(let y of [-.4,.4]){const o=cyl(head,steel,x,y,-.532,.038,.038,.014);o.rotation.x=pi/2}
 for(let x=-3;x<=3;x++)for(let y=-2;y<=2;y++)if(x*x+y*y<12)ball(head,0x615e58,x*.074,y*.074,-.53,.021,.021,.007)
 // A reading lamp, linen-bound books and a pencil
 const lamp=group(scene,-2.34,0,-1.29), enamel=mat(0x397571,.28),brass=mat(0xc79451,.34,{metalness:.27})
 ao(lamp,0,.006,0,1.8,1.4)
 cyl(lamp,enamel,0,.07,0,.49,.57,.124)
 cyl(lamp,brass,0,.142,0,.124,.144,.06)
 tube(lamp,brass,[[0,.09,0],[-.145,1.3,0],[.051,1.87,0],[.46,2.04,0]],.045)
 const hood=group(lamp,.57,1.962,0);hood.rotation.z=.57
 cyl(hood,enamel,0,-.22,0,.193,.512,.48)
 cyl(hood,enamel,0,.061,0,.137,.134,.14)
 cyl(hood,brass,0,-.458,0,.51,.515,.024)
 const bulb=basic(0xffefbd)
 cyl(hood,bulb,0,-.476,0,.49,.49,.012)
 ball(hood,bulb,0,-.45,0,.17,.16,.17)
 const reading=new T.PointLight(0xffb454,.86,5);hood.add(reading);reading.position.y=-.71
 const books=group(scene,-1.79,.014,-.38)
 ao(books,.04,-.009,0,2.13,1.45)
 for(let i=0;i<3;i++){
  const b=group(books,i*.035,.098+i*.188,-i*.027)
  const m=mat([0x40636d,0xcd6a46,0xe7b755][i])
  b.rotation.y=[-.17,.03,-.093][i]
  box(b,0xf0dfbb,0,0,0,1.16,.15,.74,.013)
  for(let y of [-.078,.078])box(b,m,0,y,0,1.21,.034,.803,.016)
  box(b,m,0,0,.382,1.212,.181,.064,.031)
  for(let x of [-.48,.455,.492])box(b,brass,x,0,.416,.014,.133,.006)
  box(b,0xedd8a2,.109,0,.419,.424,.022,.004)
 }
 const mug=group(scene,1.792,.008,.405)
 ao(mug,.014,-.002,0,1.36,1.08);ao(mug,0,0,0,.94,.8)
 const ceramic=mat(0xffecce,.29)
 cyl(mug,ceramic,0,.313,0,.343,.311,.611,64)
 cyl(mug,0x4d281b,0,.623,0,.317,.317,.008,64)
 mesh(mug,new T.TorusGeometry(.332,.014,8,64),ceramic,0,.62,0).rotation.x=pi/2
 tube(mug,ceramic,[[.31,.505,0],[.54,.49,0],[.535,.244,0],[.299,.12,0]],.052)
 const foam=texture(256,256,(c,w,h)=>{
  const g=c.createRadialGradient(120,130,0,128,128,128)
  g.addColorStop(0,'#c9955c');g.addColorStop(.84,'#a36137');g.addColorStop(.94,'#edbe86');g.addColorStop(1,'#713919')
  c.fillStyle=g;c.fillRect(0,0,w,h)
  for(let n=0;n<5;n++){
   const size=1-n*.14
   c.save();c.translate(128,128-10*n);c.scale(size,size)
   c.fillStyle=n%2?'#bc7b49':'#fff3d5';c.beginPath()
   c.moveTo(0,88);c.bezierCurveTo(-184,-28,-52,-107,0,-32)
   c.bezierCurveTo(52,-107,184,-28,0,88);c.fill();c.restore()
  }
 })
 mesh(mug,new T.CircleGeometry(.308,64),mat(0xffffff,.37,{map:foam}),0,.628,0,false).rotation.x=-pi/2
 const logo=group(mug);logo.rotation.y=-.42
 for(let x of [-.065,.065])ball(logo,0x5c4234,x,.352,.326,.021,.033,.01)
 tube(logo,0x5c4234,[[-.043,.307,.328],[0,.284,.33],[.043,.307,.328]],.009)
 const plant=group(scene,2.04,0,-1.64)
 ao(plant,0,.006,0,1.96,1.38);ao(plant,0,.007,0,1.28,1.16)
 cyl(plant,0xae5934,0,.067,0,.548,.503,.127)
 cyl(plant,0xd27950,0,.47,0,.51,.394,.78)
 cyl(plant,0xe59365,0,.813,0,.55,.548,.174)
 cyl(plant,0x4b3424,0,.904,0,.513,.51,.01)
 const leafMap=texture(128,256,(c,w,h)=>{
  let g=c.createLinearGradient(0,0,128,0)
  g.addColorStop(0,'#8a944b');g.addColorStop(.48,'#d5e695');g.addColorStop(.5,'#f1f7b2')
  g.addColorStop(.52,'#b5cb78');g.addColorStop(1,'#e2ed9d')
  c.fillStyle=g;c.fillRect(0,0,w,h)
  for(let y=32;y<274;y+=23)for(let d of [-1,1]){
   c.beginPath();c.moveTo(64,y);c.quadraticCurveTo(64+d*15,y-24,64+70*d,y-29)
   c.lineWidth=2;c.strokeStyle='#fffca940';c.stroke()
  }
 })
 const fronds=[]
 for(let i=0;i<18;i++){
  const a=i*2.4, len=.48+rand()*.43
  const l=group(plant,0,.89,0);l.rotation.y=a;fronds.push(l)
  let height=.19+rand()*.61, reach=.12+rand()*.35
  if(i<4){height+=.55;reach*=.45}
  tube(l,0x558039,[[0,0,0],[reach*.25,height*.52,.01],[reach,height,0]],.012)
  const leaf=group(l,reach,height,0);leaf.rotation.z=-(i<4?.12+rand()*.71:.53+rand()*1.42);leaf.rotation.x=(rand()-.5)*.98
  const geo=new T.PlaneGeometry(len*.52,len,10,20),attr=geo.attributes.position
  for(let k=0;k<attr.count;k++){
   const x=attr.getX(k),y=attr.getY(k),s=y/len+.5
   attr.setXYZ(k,x*Math.max(0,Math.sin(s*pi))**.66,len*s,.138*Math.sin(s*pi)-Math.abs(x)*.57)
  }
  geo.computeVertexNormals()
  mesh(leaf,geo,mat([0x518953,0x73a267,0xb0c776,0x477554][i%4],.6,{map:leafMap,side:T.DoubleSide}),0,0,0)
 }
 const notebook=group(scene,-1.92,.015,1.1);notebook.rotation.y=.37
 ao(notebook,0,-.01,0,2.7,1.85)
 box(notebook,0xb76643,0,.035,0,1.63,.062,1.106,.029)
 box(notebook,0xfff0d1,0,.073,0,1.59,.068,1.074,.027)
 for(let z=-.426;z<.5;z+=.098)box(notebook,0xbcb388,0,.108,z,1.38,.001,.004)
 for(let z=-.46;z<.51;z+=.097)mesh(notebook,new T.TorusGeometry(.075,.009,6,12),brass,-.765,.086,z).rotation.y=.12
 const pencil=group(notebook,.126,.15,.028);pencil.rotation.set(pi/2,0,1)
 cyl(pencil,0x278788,0,0,0,.04,.04,1.23,6)
 cyl(pencil,0xe1b27d,0,.68,0,.007,.041,.13,6)
 cyl(pencil,black,0,.752,0,.001,.012,.04,6)
 cyl(pencil,brass,0,-.565,0,.042,.042,.091)
 cyl(pencil,0xde7e65,0,-.648,0,.041,.041,.072)
 const doodle=texture(512,300,c=>{
  c.save();c.translate(178,98);c.rotate(-.12)
  c.lineWidth=5;c.strokeStyle='#335260d9';c.lineJoin=c.lineCap='round'
  c.beginPath();c.roundRect(-79,-65,143,118,14);c.roundRect(-67,-53,119,94,8);c.stroke()
  c.beginPath();c.moveTo(-36,64);c.lineTo(-36,53);c.moveTo(22,53);c.lineTo(22,64)
  c.moveTo(-58,63);c.lineTo(39,63);c.lineTo(47,80);c.lineTo(-63,80);c.closePath();c.stroke()
  for(let x of [-35,18]){c.beginPath();c.moveTo(x,-16);c.lineTo(x,-1);c.stroke()}
  c.beginPath();c.moveTo(-19,12);c.quadraticCurveTo(-9,23,2,12);c.stroke()
  c.restore()
  c.lineWidth=4;c.strokeStyle='#bc4e38';c.beginPath();c.moveTo(257,68);c.bezierCurveTo(229,34,264,27,263,45);c.bezierCurveTo(281,16,301,56,257,68);c.stroke()
 })
 plane(notebook,new T.MeshBasicMaterial({map:doodle,transparent:true,depthWrite:false}),0,.11,.05,1.5,.93).rotation.x=-pi/2
 // Light leaks through a branch outside. Paint the diffuse penumbra
 // once, leaving the robot and props to cast their own dynamic shadows.
 const dapples=texture(768,512,(c,w,h)=>{
  c.filter='blur(7px)'
  c.fillStyle='#67463536'
  for(let i=0;i<200;i++){
   const a=i*.53,r=105*Math.sin(i*.29)
   const x=(i<110?96:650)+r*Math.cos(a),y=125+Math.sin(i*.12)*184+r*Math.sin(a)
   c.beginPath();c.ellipse(x,y,26,9,a,0,pi*2);c.fill()
  }
 })
 const leaves=plane(scene,new T.MeshBasicMaterial({map:dapples,transparent:true,depthWrite:false,opacity:.46}),-.27,.003,-.09,6.9,5.1)
 leaves.rotation.x=-pi/2
 const sunDust=[]
 for(let i=0;i<55;i++)sunDust.push(rand()*7-3.5,rand()*3,-rand()*3)
 const motes=new T.Points(new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(sunDust,3)),new T.PointsMaterial({size:.014,transparent:true,opacity:.62,color:0xfff8d0,depthWrite:false}))
 scene.add(motes)
 // Warm pool from the desk lamp, subtle steam above the cup.
 const spill=texture(128,128,c=>{
  const g=c.createRadialGradient(64,64,0,64,64,64)
  g.addColorStop(0,'#ffe3a9bd');g.addColorStop(.33,'#ffb96959');g.addColorStop(1,'#ffb68500')
  c.fillStyle=g;c.fillRect(0,0,128,128)
 })
 const bloom=new T.Sprite(new T.SpriteMaterial({map:spill,transparent:true,opacity:.23,depthWrite:false,blending:T.AdditiveBlending}))
 bloom.position.set(0,-.58,.23);bloom.scale.setScalar(1.66);hood.add(bloom)
 const steam=[]
 for(let j=0;j<4;j++){
  const b=new T.Sprite(new T.SpriteMaterial({map:spill,transparent:true,opacity:0,depthWrite:false}))
  b.material.color.set(0xfff6ee);b.material.blending=T.AdditiveBlending
  mug.add(b);steam.push(b)
 }
 const nightWall=plane(wall,new T.MeshBasicMaterial({map:dark,transparent:true,depthWrite:false,opacity:0}),0,0,.006,16,8)
 nightWall.visible=false
 // Slivers of soft light at the edge of the diffuser above the screen.
 const aura=new T.Sprite(new T.SpriteMaterial({map:spill,color:0x50ffbb,transparent:true,depthWrite:false,blending:T.AdditiveBlending}))
 head.add(aura);aura.position.set(0,-.541,.61);aura.scale.setScalar(.28)
 const skyDay=sky.color.clone(),skyNight=new T.Color(0xbcc9ff)
 const sunDay=sun.color.clone(),sunNight=new T.Color(0x96bfff)
 let night=false,blend=0
 function updateLighting(value){
  blend=value
  nightWall.visible=value>.001;nightWall.material.opacity=value
  bloom.material.opacity=.18+.49*value
  sky.color.lerpColors(skyDay,skyNight,value);sky.intensity=1.76-1.08*value
  sun.color.lerpColors(sunDay,sunNight,value);sun.intensity=2.15-1.51*value
  front.intensity=1.08-.52*value;reading.intensity=.86+3.84*value
  screen.material.color.setScalar(1-.12*value)
  rays.material.opacity=.57*(1-value);motes.material.opacity=.62*(1-value)
  leaves.material.opacity=.55*(1-value)
  motes.visible=rays.visible=leaves.visible=value<.999
 }
 function lighting(n){
  night=n
  if(reduced.matches)updateLighting(Number(n))
 }
 let last='',blinkTime=2.3,dir=0,blink=1,smile=0,soft=0,tilt=0,signal=0,pet=0
 function express(answer){
  const now=clock()
  if(/ありがとう|やった|いいね|うれし|すごい|よろしく|よかった|たのし|いっしょ/.test(answer))smile=now+.76
  else if(/つかれ|やす|だいじょ|そば|ゆっくり|むりし|いたい/.test(answer))soft=now+1.46
  if(/かな|どお|みよ|きかせて|やろっか|なあに|なに/.test(answer))tilt=now+1.2
 }
 function paint(t,action,opening,gaze,up,heard){
  if(t>blinkTime+.176)blinkTime=t+2.7+rand()*3
  blink=t<blinkTime?1:Math.min(1,Math.abs(t-blinkTime-.088)/.08)
  const talk=action==='talk',busy=action==='think',live=action==='listen'
  const step=Math.floor(t*3)%3,joy=smile>t,calm=soft>t
  const heart=pet>t?Math.round((pet-t)*16):0
  const glint=Math.round((yaw-swivel.rotation.y)*58)
  const key=[heart,glint,action,Math.round(blink*15),Math.round(opening*16),gaze,up,joy,calm,live?Math.floor(signal*6):0,heard,busy||live?step:0].join()
  if(key===last)return;last=key
  let c=ctx
  c.clearRect(0,0,768,768)
  function fillRect(x,y,w,h,r,color){c.fillStyle=color;c.beginPath();c.roundRect(x,y,w,h,r);c.fill()}
  function oval(x,y,w,h,color){c.fillStyle=color;c.beginPath();c.ellipse(x,y,w,h,0,0,2*pi);c.fill()}
  function curve(x,y,w,h,color,width){
    c.beginPath();c.moveTo(x-w,y);c.quadraticCurveTo(x,y+h,x+w,y);c.lineWidth=width;c.strokeStyle=color;c.lineCap='round';c.stroke()
  }
  let g=c.createLinearGradient(0,0,600,620)
  g.addColorStop(0,'#292d36');g.addColorStop(.46,'#0a0d14');g.addColorStop(1,'#13141b')
  fillRect(0,0,768,768,53,g)
  fillRect(55,137,658,494,8,'#101a29')
  const ink='#fffbed',coral='#ff9f90',cy=365
  c.shadowColor='#9bdaff66';c.shadowBlur=13
  for(let s of [-1,1]){
    let x=384+s*132+gaze,y=cy+up
    if(joy)curve(x,y+8,28,-56,ink,14)
    else if(calm)curve(x,y-5,23,26,ink,13)
    else oval(x,y,25,Math.max(4,(live?46:41)*blink),ink)
    oval(384+193*s,410,joy?28:21,joy?11:8,coral)
  }
  if(talk&&opening>.06){
    oval(384,455,32,11+opening*39,ink)
    if(opening>.35)oval(384,465+opening*15,18,7+opening*6,coral)
  }else if(live)oval(384,454,13,10,ink)
  else curve(384,444,34,joy?42:30,ink,9)
  if(heart>0&&!busy&&!live&&!talk){
   c.save()
   c.translate(384,240-(1.2-heart/16)*44)
   c.scale(1+.085*Math.sin(t*10),1+.085*Math.sin(t*10))
   c.fillStyle='#ff8e86';c.globalAlpha=Math.min(1,heart/7)
   c.beginPath();c.moveTo(0,26)
   c.bezierCurveTo(-63,-10,-24,-44,0,-16)
   c.bezierCurveTo(24,-44,63,-10,0,26);c.fill();c.restore()
  }
  c.shadowBlur=0
  if(busy||live){
    c.fillStyle='#b1f9e6';c.textAlign='center';c.font='bold 26px sans-serif'
    c.fillText(live?'聞いてるよ':(heard||'考え中'),384,212,580)
    if(live)for(let i=-7;i<=7;i++){
     const h=4+signal*(28-2*Math.abs(i))*(.68+.32*Math.cos(i*4+t*19))
     fillRect(379+i*19,551-h,10,h*2,5,'#8af8d3')
    }
    else for(let i=0;i<3;i++)oval(351+i*33,550,7,i===step?10:6,i===step?'#94f7df':'#476979')
  }
  c.strokeStyle='#665554';c.lineWidth=5;c.beginPath();c.arc(384,703,21,0,2*pi);c.stroke()
  g=c.createLinearGradient(85+glint*3,142,649+glint*3,386)
  for(let [x,a] of [[0,.07],[.13,.023],[.134,.09],[.28,.045],[.283,.008],[1,.012]])g.addColorStop(x,'rgba(235,248,255,'+a+')')
  fillRect(1,1,766,766,53,g)
  // The window reflection slides on the glass when the head or camera turns.
  c.save();c.beginPath();c.roundRect(1,1,766,766,53);c.clip()
  c.transform(1,0,-.32,1,0,0)
  c.fillStyle='rgba(255,244,212,'+(.025-.016*blend)+')'
  c.fillRect(186+glint*2,0,9,790);c.fillRect(205+glint*2,0,31,790)
  c.restore()
  face.needsUpdate=true
 }
 const ray=new T.Raycaster(),point=new T.Vector2()
 let yaw=-.21,pitch=.212,zoom=1,targetYaw=yaw,targetPitch=pitch,drag,dx=0,dy=0,inside=false
 function cursor(e){
  const b=canvas.getBoundingClientRect()
  point.set((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2)
  ray.setFromCamera(point,cam)
  const hit=ray.intersectObjects([base,lamp,notebook,books],true).find(h=>!h.object.material.transparent)
  inside=null
  for(let o=hit?.object;o;o=o.parent){
   if(o===base)inside=tap
   if(o===lamp)inside=lightSwitch
   if(o===notebook||o===books)inside=openBook
  }
  canvas.style.cursor=drag?'grabbing':inside?'pointer':'grab'
 }
 let pointers=new Map(),pinch=0,petStart=0
 canvas.oncontextmenu=e=>e.preventDefault()
 function stroke(t){
  if(!drag||drag.moved||drag.inside!==tap||state!=='idle'||t-drag.stamp<.56)return
  if(!drag.pet){drag.pet=true;petStart=t}
  pet=smile=t+1.16
 }
 const dist=()=>{const [a,b]=[...pointers.values()];return Math.hypot(b.x-a.x,b.y-a.y)}
 canvas.onpointerdown=e=>{
  cursor(e);canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})
  if(pointers.size===2){pinch=dist();drag=null;return}
  drag={stamp:clock(),x:e.clientX,y:e.clientY,yaw:targetYaw,pitch:targetPitch,inside}
 }
 canvas.onpointermove=e=>{
  if(pointers.has(e.pointerId))pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})
  if(pointers.size===2){const d=dist();zoom=clamp(zoom*d/Math.max(1,pinch),.82,1.48);pinch=d;return}
  if(drag){
   stroke(clock())
   if(drag.pet){
    drag.lean=clamp((e.clientX-drag.x)*.002,-.15,.15)
    return
   }
   if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<9&&!drag.moved)return
   drag.moved=true
   targetYaw=clamp(drag.yaw-(e.clientX-drag.x)*.005,-.91,.91)
   targetPitch=clamp(drag.pitch+(e.clientY-drag.y)*.004,.03,.77)
  }else cursor(e)
  dx=point.x;dy=point.y
 }
 canvas.onpointerup=e=>{
  pointers.delete(e.pointerId)
  stroke(clock())
  if(drag?.pet){drag=null;return}
  if(!drag?.moved&&drag?.inside&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<9){
   if(drag.inside===tap)smile=clock()+.46
   drag.inside()
  }
  drag=null
 }
 canvas.onpointercancel=e=>{pointers.delete(e.pointerId);drag=null}
 canvas.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.82,1.48)}
 function reset(){targetYaw=-.21;targetPitch=.212;zoom=1}
 function resize(){
  let w=canvas.clientWidth,h=canvas.clientHeight
  r.setPixelRatio(Math.min(devicePixelRatio,slow?1:1.8,Math.sqrt(2700000/(w*h))))
  r.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix()
  // Keep the cup and lamp in the portrait composition without shrinking the robot.
  const narrow=clamp((1.2-w/h)/.68,0,1)
  plant.position.x=2.58-1.12*narrow
  plant.position.y=0
  lamp.position.x=-2.34+.62*narrow;lamp.position.y=0
  lamp.scale.setScalar(1+.089*narrow)
  mug.position.x=1.79-.65*narrow;mug.position.z=.405+.33*narrow
  books.position.x=-1.79+.32*narrow
  notebook.position.x=-1.76+.43*narrow;notebook.position.z=1.1+.31*narrow
  wall.scale.setScalar(Math.max(1,cam.aspect*.61))
  r.shadowMap.needsUpdate=true
 }
 resize();addEventListener('resize',resize)
 const clock=()=>performance.now()/1000
 let prev=0,state='',changed=0,openness=0,filled=0
 const reduced=matchMedia('(prefers-reduced-motion: reduce)')
 function frame(t,action,volume,heard,level=0){
  signal=level
  let delta=Math.min(.12,t-prev);prev=t
  if(state!==action){
   state=action;changed=t
   if(state!=='idle')pet=0
  }
  stroke(t)
  if(blend!==Number(night)){
   let d=Number(night)-blend
   updateLighting(Math.abs(d)<.003?Number(night):blend+d*(1-Math.exp(-delta*7.4)))
   last=''
  }
  const elapsed=t-changed,live=action==='listen',thinking=action==='think',speaking=action==='talk'
  const f=1-Math.exp(-delta*10),idle=reduced.matches?0:1
  yaw+=(targetYaw-yaw)*f;pitch+=(targetPitch-pitch)*f
  const distance=(cam.aspect<1?Math.max(5.44,3.87/cam.aspect):5.44)/zoom
  const center=cam.aspect<.92?.74:.83
  cam.position.set(Math.sin(yaw)*Math.cos(pitch)*distance,center+distance*Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)*distance)
  cam.lookAt(0,center,0)
  // Keep the wall beyond the desk throughout the viewing arc.
  wall.rotation.y=yaw*.83
  wall.position.set(-Math.sin(yaw*.83)*5.6,2.08,-Math.cos(yaw*.83)*5.6)
  const nod=(speaking&&elapsed<.71?Math.sin(elapsed*pi/.71)*.115:0)+(live&&elapsed<.43?.084*Math.sin(elapsed*pi/.43):0)
  const petAngle=pet>t?.175*Math.sin((t-petStart)*8.3)*Math.min(1,(pet-t)*2)+(drag?.lean||0)*.7:0
  if(t>filled){dir=rand()-.5;filled=t+1.8+rand()*2.7}
  let y=live||speaking?clamp(yaw-.12,-.5,.5):thinking?.14:idle*(dir*.151+.038*Math.sin(t*1.21))
  y+=idle*(petAngle+(t<tilt?.148:0))
  let p=(live?-.204:thinking?-.26:-.132)+idle*(.012*Math.sin(t*1.58)+nod+(pet>t?-.11:0)+(speaking?openness*.043:0))
  for(let j=0;j<fronds.length;j++)fronds[j].rotation.z=idle*.022*Math.cos(.78*t+j*.82)
  swivel.rotation.y+=(y-swivel.rotation.y)*f*.63;neck.rotation.x+=(p-neck.rotation.x)*f*.65
  if(!slow&&(elapsed<.72||pet>t||Math.abs(swivel.rotation.y-y)>.025))r.shadowMap.needsUpdate=true
  leaves.position.x=-.27+idle*Math.sin(t*.45)*.12
  aura.visible=live;aura.material.opacity=.25+signal*.54
  ring.visible=live;led.color.set(live?0x55ffbf:0xd9dcd5);glow.intensity=live?.23:0
  openness=volume>openness?volume:openness*.42+volume*.58
  paint(t,state,openness,Math.round(thinking?23:live||speaking?0:clamp(dx*17+dir*12,-19,19)),Math.round(thinking?-18:live?0:-dy*11),heard)
  for(let [i,item] of steam.entries()){
   let u=(t*.37+i*.25)%1
   item.position.set(.061*Math.sin(6*u+i),.64+.53*u,.019)
   item.scale.set(.17+.15*u,.26+.13*u,1)
   item.material.opacity=idle*Math.sin(u*pi)*.16
  }
  motes.position.set(.08*Math.sin(t*.2),.075*Math.sin(t*.44),0)
  r.render(scene,cam)
 }
 return {frame,reset,lighting,express,smile:()=>{smile=clock()+.7}}
}
