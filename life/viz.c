/*
 * Визуализатор 2D-декомпозиции (Mongoose-веб-сервер) для Лабы №4.
 *
 * Последний MPI-процесс (рендерер) запускает веб-сервер на Mongoose
 * (mongoose.c/h взяты из проекта FASmultigrid). Вычислительные ранги
 * каждые vizrate поколений шлют ему свой локальный массив ВМЕСТЕ С
 * halo (4 стороны + углы). Сервер собирает полное поле N x N, отслеживает,
 * какие halo-границы обновились, и отдаёт всё в браузер:
 *
 *   1) СХЕМА декомпозиции: область разбита на блоки решетки Px x Py,
 *      видны halo-границы и анимация их перехода с процесса на процесс
 *      (4 фазы итерации: счёт у границ -> асинхронный обмен -> ожидание
 *      -> обновление halo).
 *   2) LIVE-вид: реальное поле игры «Жизнь» с границами процессов,
 *      подсветкой обновлённых halo-границ и стрелками обмена.
 */
#include "mongoose.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_SNAP 42
#define TAG_DONE 43
#define MAXP     64

/* ---------------- Данные рендерера ---------------- */
static int     v_N, v_P, v_Px, v_Py, v_iters;
static int     v_bx[MAXP], v_by[MAXP], v_bx1[MAXP], v_by1[MAXP];
static unsigned char *v_grid;              /* полное поле N x N               */
static unsigned char *v_halo[MAXP][4];     /* [rank][T,B,L,R] последние halo  */
static int     v_halo_have[MAXP][4];
static int     v_halo_chg[MAXP][4];        /* halo обновились в последнем снапшоте */
static int     v_live[MAXP];
static int     v_first[MAXP];
static int     v_gen, v_done;

/* ---------------- Встроенный фронтенд ---------------- */
static const char *s_html =
"<!DOCTYPE html><html><head><meta charset='utf-8'>"
"<title>Lab4 - Игра \"Жизнь\" MPI: визуализация 2D-декомпозиции</title>"
"<style>"
"body{background:#111;color:#eee;font:14px monospace;margin:0;padding:16px;"
"display:flex;flex-direction:column;gap:14px;align-items:center}"
"h1{font-size:17px;margin:0}"
".row{display:flex;gap:18px;flex-wrap:wrap;justify-content:center}"
".panel{background:#181818;border:1px solid #333;border-radius:6px;padding:12px}"
".panel h2{font-size:14px;margin:0 0 8px;color:#9cf}"
"canvas{background:#000;display:block}"
"button{background:#333;color:#fff;border:1px solid #555;padding:4px 12px;cursor:pointer;font:inherit}"
"#legend{font-size:12px;color:#aaa;max-width:1300px;line-height:1.7}"
".tag{display:inline-block;padding:1px 8px;border-radius:3px;color:#111;font-weight:bold;margin:1px}"
".ctl{margin-top:8px;font-size:12px;color:#aaa}"
"</style></head><body>"
"<h1>Игра «Жизнь» (Конвей) · MPI · 2D-декомпозиция (решетка Px×Py) с обменом halo</h1>"
"<div class='row'>"
"<div class='panel'>"
"<h2>Схема: 2D-декомпозиция и переход halo с процесса на процесс</h2>"
"<canvas id='sch' width='640' height='580'></canvas>"
"<div class='ctl'>"
"Процессов P: <input type='range' id='psl' min='1' max='16' value='4'> <span id='pv'>4</span>"
"&nbsp;&nbsp;Решетка: <span id='gridl'>2x2</span>"
"&nbsp;&nbsp;Скорость: <input type='range' id='spd' min='1' max='10' value='3'>"
"&nbsp;&nbsp;<button id='pp'>Пауза</button>"
"</div>"
"<div id='phase' style='margin-top:8px;color:#7fd;font-size:13px'></div>"
"</div>"
"<div class='panel'>"
"<h2>Live: реальное поле (данные от MPI-процессов)</h2>"
"<canvas id='live' width='512' height='512' style='width:512px;height:512px'></canvas>"
"<div id='zbtns' style='margin-top:8px;display:flex;gap:4px;flex-wrap:wrap'></div>"
"<div id='liveinfo' style='font-size:12px;color:#aaa;margin-top:6px'>"
"ожидание данных от MPI-процессов…</div>"
"</div>"
"</div>"
"<div id='legend'></div>"
"<script>"
"var cvS=document.getElementById('sch'),cxS=cvS.getContext('2d');"
"var cvL=document.getElementById('live'),cxL=cvL.getContext('2d',{alpha:false});"
"var P=4,speed=3,running=1,phase=0,phaseT=0,lastT=Date.now();"
"var zoom=null,zoomBuilt=0,zoomP=-1;"
"var LC=160;                     /* логических строк/столбцов на схеме */"
"var meta=null,lastGen=-1,metaSeen=0;"
"var PHASES=["
"'Фаза 1. Счёт клеток, прилегающих к границе подобласти (по текущим halo)',"
"'Фаза 2. Запущен асинхронный обмен (Isend/Irecv) — на фоне считается внутренность',"
"'Фаза 3. Ожидание завершения обмена halo-границ (MPI_Waitall)',"
"'Фаза 4. Halo обновлены — граничные значения получены от соседей'];"
"function rcol(p,Pp){return 'hsl('+Math.round(360*p/Math.max(1,Pp))+',75%,60%)';}"
"function factors(Pp){var b=1,i;for(i=1;i*i<=Pp;i++){if(Pp%i===0)b=i;}return [b,Pp/b];}"
"function layout(Pp){var f=factors(Pp),Px=f[0],Py=f[1],out=[];"
"var bx=Math.floor(LC/Px),rx=LC%Px,by=Math.floor(LC/Py),ry=LC%Py;"
"for(var py=0;py<Py;py++){var ay=by*py+Math.min(py,ry),ch=by+(py<ry?1:0);"
"for(var px=0;px<Px;px++){var ax=bx*px+Math.min(px,rx),cw=bx+(px<rx?1:0);"
"out.push([ax,ay,ax+cw,ay+ch]);}}"
"return out;}"
"function realBlocks(Pp){"
"if(meta&&meta.P===Pp&&meta.Px&&meta.Py){"
"var s=LC/meta.N,out=[];for(var r=0;r<Pp;r++){var b=meta.blocks[r];out.push([b[0]*s,b[1]*s,b[2]*s,b[3]*s]);}return out;}"
"return layout(Pp);}"
"function gridLabel(){var f=factors(P);document.getElementById('gridl').textContent=f[0]+'x'+f[1];}"
"function setZoom(p){"
"zoom=p;var el=document.getElementById('zbtns'),btns=el.children,i,on;"
"for(i=0;i<btns.length;i++){on=(i===0&&p===null)||(i-1===p);"
"btns[i].style.background=on?'#0af':'#333';btns[i].style.color=on?'#000':'#fff';}"
"}"
"function buildZoomButtons(m){"
"if(zoomBuilt&&m.P===zoomP)return;zoomBuilt=1;zoomP=m.P;"
"var el=document.getElementById('zbtns');el.innerHTML='';"
"var b0=document.createElement('button');b0.textContent='Все ('+m.P+')';"
"b0.onclick=function(){setZoom(null);};el.appendChild(b0);"
"var p,b;"
"for(p=0;p<m.P;p++){b=document.createElement('button');b.textContent='r'+p;"
"b.onclick=(function(pp){return function(){setZoom(pp);};})(p);el.appendChild(b);}"
"setZoom(null);"
"}"
"function arrow(x1,y1,x2,y2,col,al){"
"cxS.strokeStyle=col;cxS.fillStyle=col;cxS.globalAlpha=al;"
"cxS.beginPath();cxS.moveTo(x1,y1);cxS.lineTo(x2,y2);cxS.stroke();"
"var dx=x2-x1,dy=y2-y1,L=Math.sqrt(dx*dx+dy*dy)||1;dx/=L;dy/=L;"
"var h=5,w2=4;"
"cxS.beginPath();cxS.moveTo(x2+dx*h,y2+dy*h);"
"cxS.lineTo(x2-dy*w2,y2+dx*w2);cxS.lineTo(x2+dy*w2,y2-dx*w2);cxS.closePath();cxS.fill();"
"cxS.beginPath();cxS.moveTo(x1-dx*h,y1-dy*h);"
"cxS.lineTo(x1+dy*w2,y1-dx*w2);cxS.lineTo(x1-dy*w2,y1+dx*w2);cxS.closePath();cxS.fill();"
"cxS.globalAlpha=1;}"
"function drawSch(){"
"var w=cvS.width,h=cvS.height;"
"cxS.fillStyle='#000';cxS.fillRect(0,0,w,h);"
"var x0=44,x1=596,y0=14,y1=h-14; /* область 552x552: квадратная, по центру */"
"var scx=(x1-x0)/LC,scy=(y1-y0)/LC;"
"var f=factors(P),Px=f[0],Py=f[1];"
"var blocks=realBlocks(P);"
"var t=phaseT;"
"function LX(g){return x0+g*scx;} function LY(g){return y0+g*scy;}"
"for(var r=0;r<P;r++){"
"var b=blocks[r],X0=LX(b[0]),X1=LX(b[2]),Y0=LY(b[1]),Y1=LY(b[3]);"
"cxS.fillStyle=rcol(r,P);cxS.globalAlpha=0.20;"
"cxS.fillRect(X0,Y0,X1-X0,Y1-Y0);cxS.globalAlpha=1;"
"cxS.strokeStyle=rcol(r,P);cxS.strokeRect(X0+0.5,Y0+0.5,X1-X0-1,Y1-Y0-1);"
"cxS.fillStyle='#ddd';cxS.font='11px monospace';"
"cxS.fillText('r'+r,X0+4,Y0+12);"
"}"
"/* стены области */"
"cxS.fillStyle='#444';"
"cxS.fillRect(x0,y0,x1-x0,Math.max(1,scy));cxS.fillRect(x0,y1-Math.max(1,scy),x1-x0,Math.max(1,scy));"
"cxS.fillRect(x0,y0,Math.max(1,scx),y1-y0);cxS.fillRect(x1-Math.max(1,scx),y0,Math.max(1,scx),y1-y0);"
"/* фаза 1: подсветка колец (клеток, прилегающих к границе) */"
"if(phase===0){"
"var fl=0.22+0.22*Math.sin(t*Math.PI*4);"
"for(var r1=0;r1<P;r1++){"
"var b1=blocks[r1];"
"cxS.fillStyle='#fff';cxS.globalAlpha=fl;"
"cxS.fillRect(LX(b1[0]),LY(b1[1]),LX(b1[2])-LX(b1[0]),scy);"
"cxS.fillRect(LX(b1[0]),LY(b1[3])-scy,LX(b1[2])-LX(b1[0]),scy);"
"cxS.fillRect(LX(b1[0]),LY(b1[1]),scx,LY(b1[3])-LY(b1[1]));"
"cxS.fillRect(LX(b1[2])-scx,LY(b1[1]),scx,LY(b1[3])-LY(b1[1]));"
"cxS.globalAlpha=1;"
"}"
"}"
/* halo-границы: для каждого блока — свои 4 halo-границы (только внутренние) */
"var alH=(phase===1)?0.30+0.35*(0.5+0.5*Math.sin(t*Math.PI*6)):(phase===2?0.75:(phase===3?0.95:0.30));"
"for(var r2=0;r2<P;r2++){"
"var b2=blocks[r2];"
"if(b2[0]>0){cxS.fillStyle=rcol(r2,P);cxS.globalAlpha=alH;cxS.fillRect(LX(b2[0]-1),LY(b2[1]-1),scx,LY(b2[3])-LY(b2[1])+2*scy);cxS.globalAlpha=1;} /* левый halo (с углами) */"
"if(b2[2]<LC){cxS.fillStyle=rcol(r2,P);cxS.globalAlpha=alH;cxS.fillRect(LX(b2[2]),LY(b2[1]-1),scx,LY(b2[3])-LY(b2[1])+2*scy);cxS.globalAlpha=1;} /* правый halo */"
"if(b2[1]>0){cxS.fillStyle=rcol(r2,P);cxS.globalAlpha=alH;cxS.fillRect(LX(b2[0]-1),LY(b2[1]-1),LX(b2[2])-LX(b2[0])+2*scx,scy);cxS.globalAlpha=1;} /* верхний halo */"
"if(b2[3]<LC){cxS.fillStyle=rcol(r2,P);cxS.globalAlpha=alH;cxS.fillRect(LX(b2[0]-1),LY(b2[3]),LX(b2[2])-LX(b2[0])+2*scx,scy);cxS.globalAlpha=1;} /* нижний halo */"
"}"
/* стрелки обмена на внутренних границах */
"if(phase===1||phase===2||phase===3){"
"var dot=(t*2)%1,i,ax0,ay0;"
"for(i=0;i<P;i++){"
"var bb=blocks[i];"
"/* граница справа от блока i (если есть правый сосед): <-> */"
"if(bb[2]<LC){"
"var mx=LX(bb[2]),m1=(LY(bb[1])+LY(bb[3]))/2;"
"arrow(mx-scx*1.5,m1,mx+scx*1.5,m1,'#fff',0.9);"
"if(phase===1){cxS.globalAlpha=0.9;cxS.fillStyle='#ff0';cxS.beginPath();cxS.arc(mx-1.5*scx+dot*3*scx,m1,3,0,7);cxS.fill();cxS.fillStyle='#0ff';cxS.beginPath();cxS.arc(mx+1.5*scx-dot*3*scx,m1,3,0,7);cxS.fill();cxS.globalAlpha=1;}"
"}"
"/* граница снизу: <-> */"
"if(bb[3]<LC){"
"var my=LY(bb[3]),m2=(LX(bb[0])+LX(bb[2]))/2;"
"arrow(m2,my-scy*1.5,m2,my+scy*1.5,'#fff',0.9);"
"if(phase===1){cxS.globalAlpha=0.9;cxS.fillStyle='#ff0';cxS.beginPath();cxS.arc(m2,my-1.5*scy+dot*3*scy,3,0,7);cxS.fill();cxS.fillStyle='#0ff';cxS.beginPath();cxS.arc(m2,my+1.5*scy-dot*3*scy,3,0,7);cxS.fill();cxS.globalAlpha=1;}"
"}"
"}"
"}"
"if(phase===2){"
"cxS.fillStyle='#fa5';cxS.font='13px monospace';"
"cxS.globalAlpha=0.5+0.5*Math.sin(t*Math.PI*8);"
"cxS.fillText('MPI_Waitall — обмен идёт на фоне счёта…',x0,y0+16);cxS.globalAlpha=1;"
"}"
"document.getElementById('phase').textContent=PHASES[phase];"
"}"
"function tick(){var now=Date.now(),dt=now-lastT;lastT=now;"
"if(running){phaseT+=dt*speed/1400;if(phaseT>=1){phaseT-=1;phase=(phase+1)%4;}}"
"drawSch();requestAnimationFrame(tick);}"
"/* ---------------- live-вид ---------------- */"
"function buildLegend(m){"
"var el=document.getElementById('legend');el.innerHTML='';"
"for(var p=0;p<m.P;p++){"
"var tag=document.createElement('span');tag.className='tag';"
"tag.style.background=rcol(p,m.P);tag.textContent='rank '+p;"
"el.appendChild(tag);el.appendChild(document.createTextNode(' x:['+m.blocks[p][0]+';'+m.blocks[p][2]+') y:['+m.blocks[p][1]+';'+m.blocks[p][3]+')  '));"
"}"
"var br=document.createElement('br');el.appendChild(br);"
"var sp=document.createElement('span');sp.style.color='#888';"
"sp.textContent='Подсветка = halo-граница ОБНОВИЛАСЬ (цвет — процесса-владельца). Стрелки: направление передачи граничных строк/столбцов.';"
"el.appendChild(sp);"
"}"
"function renderLive(a,m){"
"var N=m.N,S=512;"
"if(cvL.width!==S){cvL.width=S;cvL.height=S;}"
"var img=cxL.createImageData(S,S),d=img.data;"
"var isz=(zoom!==null&&zoom>=0&&zoom<m.P);"
"var bl=isz?m.blocks[zoom]:null;"
"var rx0,ry0,rx1,ry1,rw,rh,inside,y,gy,x,gx,v,o;"
"if(isz){rx0=Math.max(0,bl[0]-1);ry0=Math.max(0,bl[1]-1);rx1=Math.min(N,bl[2]+1);ry1=Math.min(N,bl[3]+1);}"
"else{rx0=0;ry0=0;rx1=N;ry1=N;}"
"rw=rx1-rx0;rh=ry1-ry0;"
"for(y=0;y<S;y++){"
"gy=ry0+Math.floor((y+0.5)*rh/S);"
"for(x=0;x<S;x++){"
"gx=rx0+Math.floor((x+0.5)*rw/S);"
"v=a[gy*N+gx];o=(y*S+x)*4;"
"inside=isz&&(gx>=bl[0]&&gx<bl[2]&&gy>=bl[1]&&gy<bl[3]);"
"if(inside||!isz){if(v){d[o]=225;d[o+1]=238;d[o+2]=255;}else{d[o]=8;d[o+1]=10;d[o+2]=14;}}"
"else{if(v){d[o]=110;d[o+1]=220;d[o+2]=110;}else{d[o]=26;d[o+1]=34;d[o+2]=30;}}"
"d[o+3]=255;"
"}"
"}"
"cxL.putImageData(img,0,0);"
"if(!isz){"
"var sc=S/N,th=Math.max(1,Math.ceil(sc));"
"for(var p=0;p<m.P;p++){"
"var b=m.blocks[p],hc=m.halo[p];"
"if(p>0||true){/* границы блоков */"
"if(hc[2]){/* левый halo обновился: столбец b[0]-1 */"
"var xl=Math.floor((b[0]-1)*sc);"
"cxL.fillStyle=rcol(p,m.P);cxL.globalAlpha=0.6;cxL.fillRect(Math.max(0,xl-th/2),0,th,S);cxL.globalAlpha=1;}"
"if(hc[3]){var xr=Math.floor(b[2]*sc);"
"cxL.fillStyle=rcol(p,m.P);cxL.globalAlpha=0.6;cxL.fillRect(Math.min(S-1,xr),0,th,S);cxL.globalAlpha=1;}"
"if(hc[0]){var yt=Math.floor((b[1]-1)*sc);"
"cxL.fillStyle=rcol(p,m.P);cxL.globalAlpha=0.6;cxL.fillRect(0,Math.max(0,yt-th/2),S,th);cxL.globalAlpha=1;}"
"if(hc[1]){var yb2=Math.floor(b[3]*sc);"
"cxL.fillStyle=rcol(p,m.P);cxL.globalAlpha=0.6;cxL.fillRect(0,Math.min(S-1,yb2),S,th);cxL.globalAlpha=1;}"
"}"
"}"
"/* линии границ процессов + стрелки */"
"for(var p2=1;p2<m.Px;p2++){}"
"var seen={ };"
"for(var p3=0;p3<m.P;p3++){"
"var bb2=m.blocks[p3];"
"var vk='v'+bb2[2];if(!seen[vk]&&bb2[2]<N){seen[vk]=1;"
"var xv=Math.floor(bb2[2]*sc);cxL.fillStyle='#0af';cxL.globalAlpha=0.7;cxL.fillRect(xv,0,1,S);cxL.globalAlpha=1;"
"cxL.fillStyle='#7fd';"
"cxL.beginPath();cxL.moveTo(S/2+20,S/2-6);cxL.lineTo(S/2+20,S/2+6);cxL.lineTo(S/2+28,S/2);cxL.closePath();cxL.fill();"
"cxL.beginPath();cxL.moveTo(S/2-20,S/2-6);cxL.lineTo(S/2-20,S/2+6);cxL.lineTo(S/2-28,S/2);cxL.closePath();cxL.fill();}"
"var hk='h'+bb2[3];if(!seen[hk]&&bb2[3]<N){seen[hk]=1;"
"var yh=Math.floor(bb2[3]*sc);cxL.fillStyle='#0af';cxL.globalAlpha=0.7;cxL.fillRect(0,yh,S,1);cxL.globalAlpha=1;}"
"}"
"}"
"if(isz){"
"var zx0=(bl[0]-rx0)*S/rw,zy0=(bl[1]-ry0)*S/rh;"
"var zx1=(bl[2]-rx0)*S/rw,zy1=(bl[3]-ry0)*S/rh;"
"cxL.strokeStyle=rcol(zoom,m.P);cxL.lineWidth=2;cxL.strokeRect(zx0+1,zy0+1,zx1-zx0-2,zy1-zy0-2);cxL.lineWidth=1;"
"var hcz=m.halo[zoom],c=rcol(zoom,m.P),hw=2;"
"if(hcz[2]){cxL.fillStyle=c;cxL.globalAlpha=0.9;cxL.fillRect(zx0-hw,0,hw,S);cxL.globalAlpha=1;}"
"if(hcz[3]){cxL.fillStyle=c;cxL.globalAlpha=0.9;cxL.fillRect(zx1,0,hw,S);cxL.globalAlpha=1;}"
"if(hcz[0]){cxL.fillStyle=c;cxL.globalAlpha=0.9;cxL.fillRect(0,zy0-hw,S,hw);cxL.globalAlpha=1;}"
"if(hcz[1]){cxL.fillStyle=c;cxL.globalAlpha=0.9;cxL.fillRect(0,zy1,S,hw);cxL.globalAlpha=1;}"
"cxL.fillStyle='#fff';cxL.font='13px monospace';"
"cxL.fillText('rank '+zoom+'  x:['+bl[0]+';'+bl[2]+') y:['+bl[1]+';'+bl[3]+')  —  блок + halo (зелёное кольцо)',8,18);"
"}"
"}"
"function pollLive(){"
"fetch('/api/meta').then(function(r){return r.ok?r.json():null;}).then(function(m){"
"if(!m)return;"
"if(!metaSeen){metaSeen=1;P=m.P;document.getElementById('psl').value=P;document.getElementById('pv').textContent=P;gridLabel();buildZoomButtons(m);}"
"meta=m;"
"document.getElementById('liveinfo').textContent='gen '+m.gen+'/'+m.iters+' · P='+m.P+' ('+m.Px+'x'+m.Py+') · N='+m.N+' · живых клеток: '+m.cells+(m.done?' · РАСЧЁТ ЗАВЕРШЁН':'');"
"if(m.gen!==lastGen){lastGen=m.gen;"
"fetch('/api/grid').then(function(r){return r.ok?r.arrayBuffer():null;}).then(function(buf){"
"if(buf)renderLive(new Uint8Array(buf),m);});}"
"buildLegend(m);"
"}).catch(function(){});"
"setTimeout(pollLive,400);"
"}"
"document.getElementById('psl').onchange=function(){P=+this.value;document.getElementById('pv').textContent=P;gridLabel();};"
"document.getElementById('spd').onchange=function(){speed=+this.value;};"
"document.getElementById('pp').onclick=function(){running=running?0:1;this.textContent=running?'Пауза':'Старт';};"
"gridLabel();pollLive();requestAnimationFrame(tick);"
"</script></body></html>";

/* ---------------- HTTP-обработчик ---------------- */
static void fn(struct mg_connection *c, int ev, void *ev_data)
{
    if (ev != MG_EV_HTTP_MSG) return;
    struct mg_http_message *hm = (struct mg_http_message *)ev_data;
    struct mg_str uri = hm->uri;

    if (mg_match(uri, mg_str("/"), NULL)) {
        mg_http_reply(c, 200, "Content-Type: text/html; charset=utf-8\r\n", "%s", s_html);
    }
    else if (mg_match(uri, mg_str("/api/meta"), NULL)) {
        char buf[8192];
        int n = 0, p, cells = 0, ready = 1;
        for (p = 0; p < v_P; p++) {
            cells += v_live[p];
            if (!v_first[p]) ready = 0;
        }
        n += snprintf(buf + n, sizeof(buf) - n,
                      "{\"gen\":%d,\"iters\":%d,\"N\":%d,\"P\":%d,\"Px\":%d,\"Py\":%d,"
                      "\"cells\":%d,\"done\":%d,\"ready\":%d,\"blocks\":[",
                      v_gen, v_iters, v_N, v_P, v_Px, v_Py, cells, v_done, ready);
        for (p = 0; p < v_P; p++)
            n += snprintf(buf + n, sizeof(buf) - n, "%s[%d,%d,%d,%d]", p ? "," : "",
                          v_bx[p], v_by[p], v_bx1[p], v_by1[p]);
        n += snprintf(buf + n, sizeof(buf) - n, "],\"halo\":[");
        for (p = 0; p < v_P; p++)
            n += snprintf(buf + n, sizeof(buf) - n, "%s[%d,%d,%d,%d]", p ? "," : "",
                          v_halo_chg[p][0], v_halo_chg[p][1],
                          v_halo_chg[p][2], v_halo_chg[p][3]);
        n += snprintf(buf + n, sizeof(buf) - n, "]}");
        mg_http_reply(c, 200, "Content-Type: application/json\r\n", "%s", buf);
    }
    else if (mg_match(uri, mg_str("/api/grid"), NULL)) {
        int ready = 1, p;
        for (p = 0; p < v_P; p++)
            if (!v_first[p]) ready = 0;
        if (!ready) {
            mg_http_reply(c, 404, "", "not ready\n");
            return;
        }
        size_t data_len = (size_t)v_N * (size_t)v_N;
        size_t hdr_len  = 256;
        char *resp = (char *)malloc(hdr_len + data_len);
        if (!resp) {
            mg_http_reply(c, 500, "", "OOM\n");
            return;
        }
        int n = snprintf(resp, hdr_len,
                         "HTTP/1.1 200 OK\r\n"
                         "Content-Type: application/octet-stream\r\n"
                         "Cache-Control: no-cache\r\n"
                         "Content-Length: %lu\r\n"
                         "Connection: close\r\n\r\n",
                         (unsigned long)data_len);
        memcpy(resp + n, v_grid, data_len);
        mg_send(c, resp, (size_t)n + data_len);
        free(resp);
        c->is_draining = 1;
    }
    else {
        mg_http_reply(c, 404, "", "Not found\n");
    }
}

/* ---------------- Обработка одного снапшота от ранга p ----------------
 * hdr: gen, x0, y0, x1, y1, nx_l (= nx+2), ny_l (= ny+2), live            */
static void handle_snapshot(int p, const int *hdr, const unsigned char *local)
{
    int gen = hdr[0], x0 = hdr[1], y0 = hdr[2], x1 = hdr[3], y1 = hdr[4];
    int nxl = hdr[5], nyl = hdr[6], live = hdr[7];
    int nx = nxl - 2, ny = nyl - 2;
    int i, k;

    /* Внутренние строки блока: локальные 1..ny -> глобальные y0..y1-1 */
    for (i = 1; i <= ny; i++)
        memcpy(v_grid + (size_t)(y0 + i - 1) * v_N + x0,
               local + (size_t)i * nxl + 1, nx);

    /* Верхний halo: локальная строка 0, столбцы 1..nx (глобальная строка y0-1) */
    if (y0 > 0) {
        const unsigned char *h = local + 1;
        int diff = 0;
        for (k = 0; k < nx; k++)
            if (v_halo_have[p][0] && h[k] != v_halo[p][0][k]) diff++;
        v_halo_chg[p][0] = v_halo_have[p][0] ? (diff > 0) : 0;
        memcpy(v_halo[p][0], h, nx);
        v_halo_have[p][0] = 1;
    }
    else
        v_halo_chg[p][0] = 0;

    /* Нижний halo: локальная строка nyl-1 (глобальная строка y1) */
    if (y1 < v_N) {
        const unsigned char *h = local + (size_t)(nyl - 1) * nxl + 1;
        int diff = 0;
        for (k = 0; k < nx; k++)
            if (v_halo_have[p][1] && h[k] != v_halo[p][1][k]) diff++;
        v_halo_chg[p][1] = v_halo_have[p][1] ? (diff > 0) : 0;
        memcpy(v_halo[p][1], h, nx);
        v_halo_have[p][1] = 1;
    }
    else
        v_halo_chg[p][1] = 0;

    /* Левый halo: локальный столбец 0, строки 1..ny (глобальный столбец x0-1) */
    if (x0 > 0) {
        int diff = 0;
        for (i = 1; i <= ny; i++) {
            unsigned char h = local[(size_t)i * nxl + 0];
            if (v_halo_have[p][2] && h != v_halo[p][2][i - 1]) diff++;
            v_halo[p][2][i - 1] = h;
        }
        v_halo_chg[p][2] = v_halo_have[p][2] ? (diff > 0) : 0;
        v_halo_have[p][2] = 1;
    }
    else
        v_halo_chg[p][2] = 0;

    /* Правый halo: локальный столбец nxl-1 (глобальный столбец x1) */
    if (x1 < v_N) {
        int diff = 0;
        for (i = 1; i <= ny; i++) {
            unsigned char h = local[(size_t)i * nxl + nxl - 1];
            if (v_halo_have[p][3] && h != v_halo[p][3][i - 1]) diff++;
            v_halo[p][3][i - 1] = h;
        }
        v_halo_chg[p][3] = v_halo_have[p][3] ? (diff > 0) : 0;
        v_halo_have[p][3] = 1;
    }
    else
        v_halo_chg[p][3] = 0;

    v_live[p] = live;
    v_first[p] = 1;
    if (gen > v_gen) v_gen = gen;
}

/* ---------------- Запуск сервера (рендерер) ---------------- */
void viz_server_run(int N, int Px, int Py, const int *bx, const int *by,
                    const int *bx1, const int *by1,
                    const char *port, int iters)
{
    struct mg_mgr mgr;
    int p, done_count = 0;

    v_N = N; v_P = Px * Py; v_Px = Px; v_Py = Py; v_iters = iters;
    for (p = 0; p < v_P && p < MAXP; p++) {
        v_bx[p] = bx[p]; v_by[p] = by[p]; v_bx1[p] = bx1[p]; v_by1[p] = by1[p];
        v_halo[p][0] = (unsigned char *)malloc((size_t)N);
        v_halo[p][1] = (unsigned char *)malloc((size_t)N);
        v_halo[p][2] = (unsigned char *)malloc((size_t)N);
        v_halo[p][3] = (unsigned char *)malloc((size_t)N);
        memset(v_halo[p][0], 0, (size_t)N);
        memset(v_halo[p][1], 0, (size_t)N);
        memset(v_halo[p][2], 0, (size_t)N);
        memset(v_halo[p][3], 0, (size_t)N);
    }
    v_grid = (unsigned char *)calloc((size_t)N * (size_t)N, 1);
    if (!v_grid) {
        fprintf(stderr, "[viz] нет памяти под поле N x N\n");
        return;
    }

    mg_mgr_init(&mgr);
    fprintf(stderr, "[viz] Mongoose-сервер запущен: %s\n", port);
    mg_http_listen(&mgr, port, fn, NULL);

    for (;;) {
        int flag;
        MPI_Status st;

        /* Приём снапшотов (неблокирующий) */
        while (MPI_Iprobe(MPI_ANY_SOURCE, TAG_SNAP, MPI_COMM_WORLD, &flag, &st) == MPI_SUCCESS && flag) {
            int hdr[8];
            MPI_Recv(hdr, 8, MPI_INT, st.MPI_SOURCE, TAG_SNAP, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (st.MPI_SOURCE >= 0 && st.MPI_SOURCE < v_P) {
                size_t sz = (size_t)hdr[5] * (size_t)hdr[6];
                unsigned char *local = (unsigned char *)malloc(sz);
                MPI_Recv(local, (int)sz, MPI_UNSIGNED_CHAR, st.MPI_SOURCE, TAG_SNAP,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                handle_snapshot(st.MPI_SOURCE, hdr, local);
                free(local);
            }
        }
        /* DONE от вычислительных рангов */
        while (MPI_Iprobe(MPI_ANY_SOURCE, TAG_DONE, MPI_COMM_WORLD, &flag, &st) == MPI_SUCCESS && flag) {
            MPI_Recv(NULL, 0, MPI_BYTE, st.MPI_SOURCE, TAG_DONE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (++done_count >= v_P) {
                v_done = 1;
                fprintf(stderr, "[viz] все %d вычислительных рангов завершили работу\n", v_P);
            }
        }

        mg_mgr_poll(&mgr, 20);
        if (v_done) break;
    }

    mg_mgr_free(&mgr);
    for (p = 0; p < v_P && p < MAXP; p++) {
        free(v_halo[p][0]); free(v_halo[p][1]);
        free(v_halo[p][2]); free(v_halo[p][3]);
    }
    free(v_grid);
    v_grid = NULL;
}
