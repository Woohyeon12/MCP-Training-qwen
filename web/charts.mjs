import {displayScale,formatNumber} from './presentation.mjs';
let bundle;
export async function library(){
  bundle??=import('./vendor/echarts.min.js').then(m=>globalThis.echarts||m.default);
  return bundle;
}
const palette=['#08786d','#41639c','#b94929','#745c96','#896832','#4c93af','#93427c','#44794b'];

const font='Malgun Gothic, Apple SD Gothic Neo, sans-serif';

export function chartOptions(spec,interactive=false){
  const {labels,series,threshold,highlight=[],unit,type='bar'}=spec;
  const display=spec.display||displayScale(spec);
  const digits=v=>formatNumber(v/display.factor,display.factor===1?4:2);
  const dataLabel=v=>display.factor>1?formatNumber(v/display.factor,2,2):digits(v);
  const axisLabels=labels.map((label,i)=>spec.partial&&i===labels.length-1?label+' 누계':label);
  const compact=labels.length>12;
  const hasLine=Number.isFinite(threshold);
  const line=type==='line';
  const small=labels.length<=7;
  const legendHeight=series.length>1?Math.ceil(series.reduce((n,s)=>n+Math.max(85,48+s.name.length*12),0)/780)*23:0;
  return {
    animation:false,backgroundColor:'#ffffff',color:palette,textStyle:{fontFamily:font},
    title:{text:spec.title+(display.unit?'   {unit|'+display.unit+'}':''),left:10,top:10,
      textStyle:{fontSize:15,fontWeight:650,color:'#162f40',rich:{unit:{fontSize:12,fontWeight:400,color:'#536e78'}}}},
    legend:{show:series.length>1,top:41,left:10,right:10,itemGap:22,itemWidth:24,itemHeight:9,type:interactive?'scroll':'plain',textStyle:{color:'#4f6574'},selectedMode:interactive},
    grid:{top:61+(interactive?Math.min(legendHeight,23):legendHeight),left:15,right:22,bottom:compact?60:18,containLabel:true},
    tooltip:interactive?{trigger:'axis',renderMode:'richText',axisPointer:{type:line?'line':'shadow'},valueFormatter:x=>x==null?'자료 없음':dataLabel(x)+display.unit+(display.factor>1?' ('+formatNumber(x,4)+unit+')':'')}:undefined,
    dataZoom:interactive&&compact?[{type:'inside',zoomOnMouseWheel:'ctrl'},{type:'slider',height:16,bottom:10}]:[],
    xAxis:{type:'category',data:axisLabels,axisTick:{show:false},axisLine:{lineStyle:{color:'#cbd8dd'}},
      axisLabel:{color:'#435d6b',margin:14,hideOverlap:true,formatter:x=>String(x).length>14?String(x).slice(0,13)+'…':x}},
    yAxis:{type:'value',splitNumber:4,minInterval:['건','편','명','회'].includes(unit)?1:undefined,axisLabel:{formatter:digits,color:'#526a79'},
      splitLine:{lineStyle:{color:'#e2eaeb',type:'solid'}}},
    series:series.map((s,j)=>({
      type,name:s.name,barMaxWidth:60,showSymbol:!compact,symbol:j%2?'diamond':'circle',symbolSize:j%2?10:7,connectNulls:false,
      lineStyle:{width:2.6,type:j%2?'dashed':'solid'},itemStyle:line?{borderWidth:1,borderColor:'#ffffff'}:{borderRadius:[4,4,0,0]},
      data:s.values.map((v,i)=>{
        const selected=highlight.includes(labels[i]);
        const inside=!line&&hasLine&&v>0&&Math.abs(v-threshold)<Math.abs(threshold)*.12;
        if(!inside&&!selected)return v;
        return {value:v,itemStyle:selected?{color:'#b75118'}:{},
          label:inside?{position:'insideTop',distance:24,color:'white',fontWeight:700}:{color:'#98441e',fontWeight:700}};
      }),
      label:{show:small&&series.length<=2,color:palette[j%palette.length],fontWeight:600,fontSize:12,position:'top',formatter:p=>p.value==null?'':dataLabel(p.value)},
      labelLayout:{hideOverlap:true},
      markLine:hasLine&&j===0?{symbol:'none',silent:true,lineStyle:{color:'#84402a',type:'dashed',width:1.5},
        label:{formatter:'기준 '+digits(threshold)+display.unit,position:'insideEndTop',backgroundColor:'#fff8ef',padding:[3,6],color:'#8b4327'},
        data:[{yAxis:threshold}]}:undefined
    }))
  };
}
export async function renderSVG(spec){
  const echarts=await library();
  const plot=echarts.init(null,null,{renderer:'svg',ssr:true,width:840,height:332+Math.max(0,Math.ceil(spec.series.length/4)-1)*24});
  try{
    plot.setOption(chartOptions(spec));
    return plot.renderToSVGString();
  }finally{plot.dispose();}
}
export async function interactivePlot(box,spec){
  const echarts=await library();
  if(!box.isConnected||!box.clientWidth)return ()=>{};
  const chart=echarts.init(box,null,{renderer:'svg'});
  chart.setOption(chartOptions(spec,true));
  const observer=new ResizeObserver(()=>{if(box.clientWidth)chart.resize();});
  observer.observe(box);
  return ()=>{observer.disconnect();chart.dispose();};
}
