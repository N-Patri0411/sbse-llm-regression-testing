import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';
import { Presentation, PresentationFile, registerPdfFontFace } from '@oai/artifact-tool';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const DECK_DIR = path.join(ROOT, 'report', 'deck');
const STAGE = path.join(DECK_DIR, '.llm8-build');
const OUT = path.join(DECK_DIR, 'output');
const FINAL = path.join(OUT, 'VP8_SBSE_Final_Presentation_2026.pptx');
const CANDIDATE = path.join(STAGE, 'candidate.pptx');
const SKILL_DIR = 'C:/Users/Geniu/.codex/plugins/cache/openai-primary-runtime/presentations/26.1208.11412/skills/presentations';
const SKILL_HELPER = path.join(SKILL_DIR, 'container_tools/artifact_tool_utils.mjs');
const HELPER = await import(pathToFileURL(SKILL_HELPER).href);
const { resolvePresentationFont, makeSpeakerNotesParagraphs, finalizePresentation } = HELPER;
const py = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1208-852-0_26.1208.852.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const FONT = 'Arial';
registerPdfFontFace({family:FONT,source:await fs.readFile('C:/Windows/Fonts/arial.ttf')});
const D = JSON.parse(await fs.readFile(path.join(DECK_DIR, 'slide_data.json'), 'utf8'));
const IMG = path.join(ROOT, 'report', 'figures', 'vp8_search_cover.png');

const C = {
  navy: '#10263A', ink: '#1C2D3F', teal: '#168C84', coral: '#E9785B', gold: '#D9A83F',
  purple: '#8B65B5', blue: '#277DA1', slate: '#566473', paper: '#FBFAF6', white: '#FFFFFF',
  muted: '#788592', pale: '#EAF1F2', line: '#D9E0E4', green: '#2D9B78', red: '#C96552',
};
const W = 1280, H = 720;
const ppt = Presentation.create({ slideSize: { width: W, height: H } });

function box(slide, name, x, y, w, h, fill='none', stroke='none', sw=0, geometry='rect') {
  return slide.shapes.add({ name, geometry, position:{left:x,top:y,width:w,height:h}, fill,
    line:{style:'solid',fill:stroke,width:sw} });
}
function text(slide, name, value, x,y,w,h, opts={}) {
  const s=box(slide,name,x,y,w,h,'none','none',0,'textbox'); s.text=value;
  s.text.style={fontSize:opts.size??'16pt',typeface:FONT,color:opts.color??C.ink,
    bold:opts.bold??false,alignment:opts.align??'left',verticalAlignment:opts.valign??'top'};
  return s;
}
function line(slide,name,x1,y1,x2,y2,color=C.line,width=2) {
  return slide.shapes.add({name,geometry:'line',position:{left:x1,top:y1,width:x2-x1,height:y2-y1},
    fill:'none',line:{style:'solid',fill:color,width}});
}
function arrow(slide,name,x,y,w,h,color=C.teal) {
  return slide.shapes.add({name,geometry:'rightArrow',position:{left:x,top:y,width:w,height:h},fill:color,
    line:{style:'solid',fill:color,width:0.5}});
}
function footer(slide,n,source='Source: VP8 measured releases; study raw runs in repository.') {
  line(slide,`footer-rule-${n}`,54,678,1226,678,C.line,1);
  text(slide,`source-${n}`,source,56,684,1085,20,{size:'8.5pt',color:C.muted});
  text(slide,`page-${n}`,String(n),1186,683,38,20,{size:'9pt',color:C.muted,align:'right'});
}
function heading(slide,title,subtitle,n,source) {
  text(slide,`title-${n}`,title,56,40,1165,48,{size:'27pt',bold:true,color:C.navy});
  text(slide,`subtitle-${n}`,subtitle,58,99,1160,54,{size:'15.5pt',color:C.slate});
  footer(slide,n,source);
}
function notes(slide,cues,sources) {
  slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});
}
function styleTable(table, rows, cols, headerFill=C.navy, fontSize='11pt') {
  table.borders.assign({style:'solid',fill:C.line,width:0.8});
  for(let r=0;r<rows;r++) for(let c=0;c<cols;c++) {
    const cell=table.getCell(r,c);
    cell.fill=r===0?headerFill:(r%2===0?'#F1F5F5':C.white);
    cell.text.style={fontSize:r===0?'10.5pt':fontSize,typeface:FONT,
      color:r===0?C.white:C.ink,bold:r===0,verticalAlignment:'middle'};
  }
}

// 1. Cover
{
  const s=ppt.slides.add();
  box(s,'cover-background',0,0,W,H,C.navy,'none',0);
  text(s,'cover-kicker','SEARCH-BASED SOFTWARE ENGINEERING',80,84,720,34,{size:'12pt',bold:true,color:'#A9D9D4'});
  text(s,'cover-title','Choosing VP8\nconfigurations to retest',80,148,730,160,{size:'34pt',bold:true,color:C.white});
  text(s,'cover-subtitle','NSGA-II first; then an LLM comparison.',84,330,730,60,{size:'19pt',color:'#E5ECEC'});
  // Schematic configuration branching motif, constructed from editable shapes.
  for(let i=0;i<5;i++){const y=162+i*73;box(s,`cover-config-${i}`,900,y,220,42,i%2?'#173A4D':'#1E4C5C','#56B4A9',1.2,'roundRect');text(s,`cover-config-label-${i}`,`Option combination ${i+1}`,918,y+10,184,24,{size:'11pt',color:C.white,align:'center'});}
  for(let i=0;i<5;i++){const y1=183+i*73, y2=328; line(s,`cover-branch-${i}`,1121,Math.min(y1,y2),1181,Math.max(y1,y2),C.teal,1.5);}
  box(s,'cover-selected-suite',1177,287,50,82,C.teal,'none',0,'roundRect');text(s,'cover-suite-label','RETEST\nSUITE',1178,308,48,45,{size:'8pt',bold:true,color:C.white,align:'center'});
  text(s,'cover-authors','Nishanth Patri  |  Bharath Kamma',84,604,620,32,{size:'14pt',color:C.white});
  text(s,'cover-study','13 transitions  |  30 seeds  |  640 evaluations per run',84,641,820,24,{size:'10pt',color:'#C7D1D7'});
  notes(s,['Open with the practical choice: which VP8 configurations should be retested after a release?','Explain the narrative: first build and validate the NSGA-II search, then test whether richer LLM-created starting suites help.'],['Configuration motif is schematic, not VP8 output.','Study results: results/llm8_full_study/.']);
}

// 2. Search space and motivation
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'Why suite selection needs search','Every release creates a costly decision across an enormous set of possible test suites.',2,'Source: VP8 configuration measurement dataset and project data audit.');
  text(s,'big-config-count','2,256',62,202,420,110,{size:'62pt',bold:true,color:C.teal});
  text(s,'config-label','eligible configurations',72,309,430,40,{size:'22pt',bold:true,color:C.ink});
  text(s,'big-suite-count','2²²⁵⁶',660,200,510,108,{size:'58pt',bold:true,color:C.coral});
  text(s,'suite-label','possible non-empty suites (approximately)',672,306,510,42,{size:'19pt',bold:true,color:C.ink});
  line(s,'motivation-divider',604,195,604,416,C.line,2);
  text(s,'space-explanation','Even choosing which configurations to include creates a search space too large for manual enumeration.',78,392,1090,50,{size:'18pt',color:C.slate});
  const pillars=[['Detect','Find configurations with >5% runtime regressions.'],['Cover','Exercise distinct option-value pairs.'],['Control cost','Keep retest runtime manageable.']];
  const xs=[74,456,838];
  pillars.forEach(([h,b],i)=>{text(s,`mot-h-${i}`,h,xs[i],498,310,38,{size:'20pt',bold:true,color:[C.coral,C.teal,C.blue][i]});text(s,`mot-b-${i}`,b,xs[i],542,330,78,{size:'15pt',color:C.ink});});
  notes(s,['2,256 is the cleaned common configuration universe used in every release.','A test suite is any non-empty subset, hence 2 to the 2,256 power candidate suites.','The central motivation is the three-way tradeoff: regression detection, feature coverage, and execution cost.'],['Data audit: data/VP8/README.md and report/report_final.md.']);
}

// 3. Fitness function
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'Fitness: reward detection and breadth, price runtime','One suite is a binary vector; NSGA-II keeps the three objectives separate.',3,'Source: vp8sbse/fitness.py; regression threshold τ = 5%.');
  text(s,'representation','Representation',64,184,340,38,{size:'20pt',bold:true,color:C.teal});
  text(s,'genotype','x ∈ {0,1}²²⁵⁶, x ≠ 0',64,233,490,50,{size:'23pt',bold:true,color:C.navy});
  text(s,'genotype-explain','A bit set to 1 means that configuration is in the retest suite.',66,286,480,56,{size:'15pt',color:C.slate});
  line(s,'fitness-separator',603,180,603,610,C.line,2);
  const formulas=[
    ['Regression recall','R(S) = regressions detected ÷ all qualifying regressions'],
    ['Feature-pair coverage','Q(S) = distinct eligible feature-value pairs covered ÷ all pairs'],
    ['Execution cost','C(S) = Σ runtime of each selected configuration in the new release'],
    ['Severity (reported too)','SR(S) weights detected regressions by slowdown size; D = ½R + ½SR'],
  ];
  formulas.forEach((p,i)=>{const y=178+i*105;text(s,`fit-head-${i}`,p[0],650,y,550,31,{size:'17pt',bold:true,color:i===2?C.coral:C.teal});text(s,`fit-formula-${i}`,p[1],652,y+37,550,58,{size:'13pt',color:C.ink});});
  text(s,'fitness-direction','NSGA-II: maximize D and Q; minimize C.',66,420,500,50,{size:'18pt',bold:true,color:C.navy});
  text(s,'fitness-na','If a transition has no >5% regressions, recall is N/A; the search uses coverage and cost.',66,484,500,84,{size:'14pt',color:C.slate});
  notes(s,['Explain the genotype in plain language: a yes-or-no slot for each of the 2,256 eligible configurations.','Recall is the share of known regressing configurations that are selected. Coverage is breadth across feature-value pairs. Cost is summed measured runtime.','When a target transition has no regressors, do not call its recall zero; it is undefined.'],['Fitness implementation: vp8sbse/fitness.py.','Data and objective definitions: report/report_final.md, section 3.']);
}

// 4. NSGA-II process flow
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'How NSGA-II searches the suite space','The algorithm preserves several tradeoffs instead of collapsing everything into one score.',4,'Source: vp8sbse/search.py; Deb et al. (2002).');
  const steps=[
    ['1  Start','40 non-empty\nbinary suites'],['2  Score','D, Q and C\nfor each suite'],['3  Rank','Pareto rank +\ncrowding distance'],['4  Recombine','Tournament,\nuniform crossover'],['5  Mutate','0.0004 per bit;\nrepair empty suite'],['6  Keep','Elitist selection\nforms next front']
  ];
  const x0=50, gap=20, bw=176, by=232, bh=154;
  steps.forEach(([title,body],i)=>{
    const x=x0+i*(bw+gap); box(s,`flow-card-${i}`,x,by,bw,bh,i%2===0?'#EAF1F2':'#F4F0E9',i===2?C.teal:C.line,1.3,'roundRect');
    text(s,`flow-title-${i}`,title,x+14,by+23,bw-26,34,{size:'16pt',bold:true,color:i===2?C.teal:C.navy});
    text(s,`flow-body-${i}`,body,x+14,by+69,bw-26,66,{size:'14pt',color:C.ink});
    if(i<steps.length-1) arrow(s,`flow-arrow-${i}`,x+bw+2,by+58,16,34,C.teal);
  });
  text(s,'loop-label','Repeat offspring evaluation and non-dominated selection until the 640-evaluation budget is used.',120,454,1040,38,{size:'16pt',bold:true,color:C.slate,align:'center'});
  text(s,'fitness-landscape-note','Landscape: discrete recall jumps • coverage plateaus • competing cost and detection objectives.',94,575,1090,42,{size:'15pt',color:C.coral,bold:true,align:'center'});
  notes(s,['Walk the audience left to right. Each suite receives the same three-objective fitness evaluation.','Pareto ranking rewards solutions that cannot be improved on one objective without worsening another. Crowding distance preserves spread across that front.','Mutation probability 0.0004 means roughly 0.9 bit flips per child on average with 2,256 bits.'],['Search operators: vp8sbse/search.py.','NSGA-II: Deb et al., IEEE Transactions on Evolutionary Computation, 2002.']);
}

// 5. Convergence chart
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'The search front improves as evaluations accumulate','A representative training transition; the vertical line marks when the preference-guided arm gets its tradeoff.',5,'Source: results/llm8_full_study/runs/; median of 30 seeds per method.');
  const categories=Array.from({length:16},(_,i)=>String((i+1)*40));
  const series=[
    ['Random search','#8A96A3'],['Coverage-greedy','#D17B49'],['NSGA-II','#277DA1'],
    ['LLM8 + NSGA-II','#43AA8B'],['Matched random8 + NSGA-II','#D9A83F'],['Preference-guided LLM8','#8B65B5']
  ].map(([name,color])=>({name,values:D.convergence?.[name]??[],line:{style:'solid',fill:color,width:2.5},marker:{symbol:'circle',size:5,fill:color,line:{style:'solid',fill:color,width:1}}}));
  const chart=s.charts.add('line',{position:{left:74,top:180,width:1135,height:414},title:'Training-front hypervolume by evaluation',
    titleTextStyle:{typeface:FONT,fontSize:16,fill:C.ink},
    titlePlacement:'aboveChart',categories,series,hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:'10pt',typeface:FONT,fill:C.ink}},
    lineOptions:{smooth:false},chartFill:C.white,plotAreaFill:C.white,chartLine:{style:'solid',fill:C.line,width:1},
    xAxis:{title:{text:'Objective evaluations',textStyle:{typeface:FONT,fontSize:'10pt'}},textStyle:{fontSize:'10pt',typeface:FONT,fill:C.slate},line:{style:'solid',fill:C.line,width:1}},
    yAxis:{title:{text:'Hypervolume',textStyle:{typeface:FONT,fontSize:'10pt'}},textStyle:{fontSize:'10pt',typeface:FONT,fill:C.slate},majorGridlines:{style:'solid',fill:'#E4E9EC',width:1},line:{style:'solid',fill:C.line,width:1}}});
  text(s,'convergence-callout','320',643,205,54,25,{size:'11pt',bold:true,color:C.purple});
  line(s,'convergence-midpoint-marker',666,233,666,563,C.purple,1.4);
  notes(s,['This chart shows the target v1.6.1→v1.7.0; optimization is trained on v1.5.0→v1.6.1.','Each plotted point is the median hypervolume over 30 seeds at that evaluation count.','At 320, the preference-guided arm uses its balanced coverage-cost profile. Search-front hypervolume measures training quality, not held-out recall.'],['Generated from raw JSON histories in results/llm8_full_study/runs/.']);
}

// 6. Study design and population arms
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'One controlled comparison, six search methods','All methods share the same problem, 640-evaluation budget and 30 random seeds.',6,'Source: results/llm8_full_study/design.json and run_manifest.json.');
  const rows=[
    ['Random search','Random suites throughout'],['Coverage-greedy','Sampled additions, coverage and cost'],['Standard NSGA-II','40 random initial suites'],
    ['LLM8 + NSGA-II','8 cached LLM suites + 32 random'],['Matched random8 + NSGA-II','8 random suites matched to LLM suite sizes + 32 random'],
    ['Preference-guided LLM8','LLM8 + 32 random; preference at evaluation 320']
  ];
  const vals=[['Method','Starting population / rule'],...rows];
  const t=s.tables.add({rows:vals.length,columns:2,left:72,top:178,width:1134,height:316,columnWidths:[355,779],values:vals});
  styleTable(t,vals.length,2,C.navy,'12pt');
  text(s,'design-metrics-a','13',78,530,260,42,{size:'28pt',bold:true,color:C.teal});
  text(s,'design-metrics-b','target transitions',78,571,260,27,{size:'12pt',color:C.slate});
  text(s,'design-metrics-c','30 × 6 × 13 = 2,340',370,531,430,42,{size:'23pt',bold:true,color:C.navy});
  text(s,'design-metrics-d','independent search runs',374,571,400,27,{size:'12pt',color:C.slate});
  text(s,'design-metrics-e','640',865,530,160,42,{size:'28pt',bold:true,color:C.coral});
  text(s,'design-metrics-f','objective evaluations each',868,571,320,27,{size:'12pt',color:C.slate});
  notes(s,['15 releases create 14 adjacent release measurements; the evaluation uses 13 training-to-target handoffs because the first release change supplies the first historical training example.','Every method has 30 seeds per target transition. Every search spends exactly 640 objective evaluations, including its initial population.','The matched-random suites are sampled across all 2,256 eligible configurations and have the exact same individual suite sizes as the eight LLM suites.'],['Study design: results/llm8_full_study/design.json.','Run records: results/llm8_full_study/runs/.']);
}

// 7. Main search comparison
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'NSGA-II builds a stronger Pareto front than simple baselines','LLM8 adds a further training-front gain; the matched-size control tests whether suite size explains it.',7,'Source: results/llm8_full_study/front_quality_tests.csv; 9 three-objective transitions.');
  const rows=[['Front contrast','Within / 9','Global / 54','Median A12']];
  const wanted=['nsga2 vs random_search','nsga2 vs coverage_greedy','llm8_nsga2 vs nsga2','llm8_nsga2 vs matched_random8_nsga2','interactive_llm8_nsga2 vs llm8_nsga2'];
  const labels={'nsga2 vs random_search':'NSGA-II vs random','nsga2 vs coverage_greedy':'NSGA-II vs greedy','llm8_nsga2 vs nsga2':'LLM8+NSGA-II vs NSGA-II','llm8_nsga2 vs matched_random8_nsga2':'LLM8+NSGA-II vs matched random8','interactive_llm8_nsga2 vs llm8_nsga2':'Preference-guided vs LLM8'};
  for(const key of wanted){const r=D.frontStats.find(x=>x.comparison===key);rows.push([labels[key],`${r.within_sig}/9`,`${r.global_sig}/54`,r.median_a12.toFixed(3)]);}
  const t=s.tables.add({rows:rows.length,columns:4,left:70,top:190,width:1140,height:318,columnWidths:[500,200,210,230],values:rows});
  styleTable(t,rows.length,4,C.navy,'12pt');
  text(s,'front-result-message','LLM8 suites improved training-front quality over random and size-matched random suites on all nine eligible transitions.',82,540,1115,64,{size:'16pt',bold:true,color:C.teal,align:'center'});
  text(s,'front-result-caveat','This is a training-front result, not proof of higher regression recall on the next release.',92,610,1100,35,{size:'12pt',color:C.slate,align:'center'});
  notes(s,['Hypervolume summarizes the amount of objective space dominated by the non-dominated front; larger is better.','Standard NSGA-II beats both random search and coverage-greedy on all nine eligible training transitions.','The LLM8 arm beats standard NSGA-II and the size-matched random8 control on all nine, even under the global Holm correction across all 54 front tests.','A12 is the probability that a random run from the left method has higher hypervolume than one from the right; 0.5 means no advantage.'],['Raw statistical rows and p-values: results/llm8_full_study/front_quality_tests.csv.']);
}

// 8. Transition-level held-out recall table
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'Held-out recall gains vary by release transition','Median recall of one suite selected from each training Pareto front; N/A means the target has no qualifying regression.',8,'Source: results/llm8_full_study/llm_wins_table.csv; medians over 30 runs.');
  const rows=[['Target transition','NSGA-II','LLM8 + NSGA-II','Matched random8','Preference-guided']];
  for(const r of D.transitions) rows.push([r.label,
    r.nsga2==null?'N/A':Number(r.nsga2).toFixed(3),r.llm8==null?'N/A':Number(r.llm8).toFixed(3),
    r.matched==null?'N/A':Number(r.matched).toFixed(3),r.interactive==null?'N/A':Number(r.interactive).toFixed(3)]);
  const t=s.tables.add({rows:rows.length,columns:5,left:64,top:168,width:1150,height:455,columnWidths:[325,170,220,220,215],values:rows});
  styleTable(t,rows.length,5,C.navy,'10.5pt');
  notes(s,['Read each row as a different future release target. Do not treat the 13 rows as interchangeable independent samples.','Recall is a proportion of target regressions caught by the single suite selected from the final front.','LLM seeding sometimes improves held-out recall versus NSGA-II, but the direction is not consistent. Compared with size-matched random seeding, three transitions differ under within-contrast correction, and only one survives the broad 220-test Holm correction.'],['Exact transition-level medians and per-seed wins: results/llm8_full_study/llm_wins_table.csv.','Paired tests, A12 and adjusted p-values: results/llm8_full_study/paired_tests.csv.']);
}

// 9. Preference-guided continuation
{
  const s=ppt.slides.add(); s.background.fill=C.paper;
  heading(s,'Preference steers the tradeoff, not the fitness function','At the midpoint, the search gets a fixed, interpretable rule for choosing coverage and cost.',9,'Source: results/llm8_full_study/design.json and paired_tests.csv.');
  const x=[74,465,856], heads=['What stays fixed','What changes at 320','What the runs show'];
  const bodies=[
    'Same three objectives: detection, feature-pair coverage and execution cost. Same LLM8+32 starting population and 640-evaluation budget.',
    'A preference profile caps cost at 10% of the full training suite and gives equal weight to coverage and cost savings. It breaks ties within Pareto rank.',
    `${D.preferenceSuiteChanges}/390 paired runs selected a different final suite. No corrected recall or coverage win over LLM8; cost differed on one transition.`
  ];
  for(let i=0;i<3;i++){text(s,`pref-head-${i}`,heads[i],x[i],207,330,36,{size:'18pt',bold:true,color:[C.teal,C.coral,C.blue][i]});line(s,`pref-rule-${i}`,x[i],247,x[i]+318,247,[C.teal,C.coral,C.blue][i],2);text(s,`pref-body-${i}`,bodies[i],x[i],271,325,165,{size:'15pt',color:C.ink});}
  text(s,'pref-definition','This automated profile is a preference proxy—not an LLM editing configurations and not a multi-engineer human study.',80,505,1114,60,{size:'17pt',bold:true,color:C.navy,align:'center'});
  text(s,'pref-cost-speed','Same evaluation budget; median search times are approximately 0.4 seconds per run. No fewer iterations or end-to-end LLM speedup was demonstrated.',90,578,1090,48,{size:'13pt',color:C.slate,align:'center'});
  notes(s,['The review is a decision point over a Pareto front: the team states its priorities, and an algorithm rule translates those priorities into survivor selection.','The fitness function remains unchanged; preference affects which non-dominated solutions are favored within a Pareto rank.','The experiment used an automated fixed profile. A live team member can supply an actual preference in the demo, but that is not a validated human study.','Cached model output means search timing excludes LLM response generation and network time.'],['Preference settings and midpoint: results/llm8_full_study/design.json.','Paired results: results/llm8_full_study/paired_tests.csv.']);
}

// 10. Conclusions and live demo handoff
{
  const s=ppt.slides.add(); s.background.fill=C.navy;
  text(s,'close-title','What we learned',64,54,1080,54,{size:'32pt',bold:true,color:C.white});
  const bullets=[
    ['1','NSGA-II is the strongest main search: its training Pareto front beats random and greedy on all 9 eligible transitions.'],
    ['2','Eight LLM seeds improve training-front quality beyond standard NSGA-II and size-matched random seeds in this dataset.'],
    ['3','Held-out regression recall remains transition-specific; the LLM did not reduce NSGA-II evaluations or search time.']
  ];
  bullets.forEach(([n,b],i)=>{const y=151+i*106;box(s,`close-number-${i}`,68,y,54,54,[C.teal,C.coral,C.gold][i],'none',0,'ellipse');text(s,`close-n-${i}`,n,68,y+8,54,38,{size:'20pt',bold:true,color:C.white,align:'center'});text(s,`close-b-${i}`,b,146,y-1,1030,63,{size:'17pt',color:C.white});});
  line(s,'demo-separator',70,494,1208,494,'#496175',1.3);
  text(s,'demo-label','LIVE RUN',74,519,180,31,{size:'12pt',bold:true,color:'#A9D9D4'});
  text(s,'demo-command','python -m experiments.llm8_comparison --output results/live_demo --methods nsga2 llm8_nsga2 interactive_llm8_nsga2 --seeds 1 --budget 640 --max-transitions 1 --verbose',74,556,1125,65,{size:'10.5pt',color:C.white});
  text(s,'demo-disclaimer','One illustrative run only; statistical claims use the 30-seed matrix.',74,626,1100,24,{size:'10pt',color:'#C4D1D8'});
  notes(s,['Close with the distinction between training optimization and future-release prediction.','The live run command shows a real VP8 transition and will print objective evaluations and the midpoint pause. One seed is for demonstration only, not statistical inference.','Invite questions about the binary representation, objective equations, why NSGA-II suits a Pareto landscape, and what the cached LLM prompt could and could not see.'],['Reproduction guide: README.md.','Raw study: results/llm8_full_study/.']);
}

await fs.mkdir(STAGE,{recursive:true}); await fs.mkdir(OUT,{recursive:true});
for (const [i,s] of ppt.slides.items.entries()) {
  const png=await ppt.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(STAGE,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const montage=await ppt.export({format:'webp',montage:true,scale:.45});
await fs.writeFile(path.join(STAGE,'montage.webp'),new Uint8Array(await montage.arrayBuffer()));
const pdf=await ppt.export({format:'pdf'});
await fs.writeFile(path.join(OUT,'VP8_SBSE_Final_Presentation_2026.pdf'),new Uint8Array(await pdf.arrayBuffer()));
await (await PresentationFile.exportPptx(ppt)).save(CANDIDATE);
// Keep editable chart workbook cells explicitly styled and exactly synchronized
// with chart caches for portable editing and accurate quantitative validation.
execFileSync(py, ['-B', path.join(DECK_DIR, 'patch_chart_workbook.py'), CANDIDATE]);
const validation=await finalizePresentation({
  requestedContentSlideCount:9,requiredNativeChartOwnerSlides:[5],requiredNativeTableOwnerSlides:[6,7,8],
  workspaceDir:ROOT,candidatePath:CANDIDATE,finalPath:FINAL,
  pythonExecutable:py,
  integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--cover-role','auto',
    '--approved-heading-slide','1','--approved-heading-slide','2','--approved-heading-slide','3','--approved-heading-slide','4','--approved-heading-slide','5','--approved-heading-slide','6','--approved-heading-slide','7','--approved-heading-slide','8','--approved-heading-slide','9',
    '--require-native-table-slide','6','--require-native-table-slide','7','--require-native-table-slide','8'],
  fontPolicy:{basis:'design',families:[FONT],scriptFonts:{symbol:'Arial'}},verifyArtifactToolImport:true,
  receiptPath:path.join(STAGE,'validation.json'),
});
console.log(JSON.stringify({font:FONT,slides:ppt.slides.items.length,final:FINAL,pdf:path.join(OUT,'VP8_SBSE_Final_Presentation_2026.pdf'),validation},null,2));
