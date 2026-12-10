from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, Preformatted
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xml.sax.saxutils import escape

OUT = Path(__file__).with_name('VP8_SBSE_Presentation_Crash_Course.pdf')
pdfmetrics.registerFont(TTFont('Arial', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialBold', 'C:/Windows/Fonts/arialbd.ttf'))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleVP', fontName='ArialBold', fontSize=23, leading=29, textColor=colors.HexColor('#10263A'), spaceAfter=16))
styles.add(ParagraphStyle(name='H1VP', fontName='ArialBold', fontSize=15, leading=19, textColor=colors.HexColor('#10263A'), spaceBefore=13, spaceAfter=7, keepWithNext=True))
styles.add(ParagraphStyle(name='H2VP', fontName='ArialBold', fontSize=11.5, leading=15, textColor=colors.HexColor('#168C84'), spaceBefore=8, spaceAfter=4, keepWithNext=True))
styles.add(ParagraphStyle(name='BodyVP', fontName='Arial', fontSize=9.5, leading=14, spaceAfter=6))
styles.add(ParagraphStyle(name='SmallVP', fontName='Arial', fontSize=8.5, leading=12, spaceAfter=4))
styles.add(ParagraphStyle(name='QuoteVP', fontName='Arial', fontSize=9.5, leading=14, leftIndent=12, rightIndent=9, textColor=colors.HexColor('#145C59'), spaceAfter=8))
styles.add(ParagraphStyle(name='MonoVP', fontName='Courier', fontSize=8, leading=11, leftIndent=10, spaceAfter=8))
styles.add(ParagraphStyle(name='CellVP', fontName='Arial', fontSize=8.5, leading=11))
styles.add(ParagraphStyle(name='CellHeadVP', fontName='ArialBold', fontSize=8.5, leading=11, textColor=colors.white))
story=[]
def p(t, style='BodyVP'): story.append(Paragraph(t, styles[style]))
def h(t): p(t,'H1VP')
def sub(t): p(t,'H2VP')
def quote(t): p('&ldquo;'+t+'&rdquo;','QuoteVP')
def table(rows, widths=None):
    cells=[[Paragraph(escape(str(v)),styles['CellHeadVP' if i==0 else 'CellVP']) for v in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#10263A')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F0F5F5')]),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#DAE2E5')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.append(t);story.append(Spacer(1,7))
def flow(lines):
    story.append(KeepTogether([Preformatted('\n'.join(lines),styles['MonoVP'])]))

p('VP8 SBSE: Presentation Crash Course','TitleVP')
p('A plain-English guide to the project, fitness function, experiments, results, and live demonstration.','BodyVP')
p('<b>The strongest defensible finding:</b> Eight cached LLM-generated starting suites improved the historical training Pareto front in this VP8 study. The improvement did not consistently translate into better held-out regression recall on the next transition.','QuoteVP')
p('<b>Presentation corrections:</b> The corrected slide 8 shows N/A for four target transitions with no qualifying regressions. The comparison command applies an automated preference; use the separate human preference demo for actual entry.','BodyVP')

h('1. The project in one minute')
quote('We studied how to select VP8 encoder configurations for regression testing. We represented a test suite as a binary vector and optimized historical regression detection, feature-pair coverage, and execution cost with NSGA-II. We compared random initialization, cached LLM initialization, preference guidance, and simple baselines. LLM seeding improved training-front hypervolume, but held-out recall on the next transition remained low and mixed.')
h('2. Overall data flow: training versus held-out target')
flow(['VP8 measured releases and eligible configurations', '                    |', '      +-------------+--------------+', '      |                            |', 'Earlier training transition    Next target transition', '      |                            |', 'Search and score suites             |', '      |                            |', 'Pareto front -> select and lock suite', '                                   |', '                     Evaluate on held-out target', '                                   |', '                     Report target R, Q, and C'])
p('Example: train on v1.5.0 to v1.6.1 and evaluate the chosen suite on v1.6.1 to v1.7.0. The next-transition outcomes are withheld from search and used retrospectively for evaluation after the suite is selected.')
table([['Metric','Where it comes from','What it means'],['HV in progress and front tables','Historical training transition','Summarizes quality and spread of the training Pareto front.'],['R in final demo summary','Held-out target transition','Fraction of target regressions included by the selected suite.'],['Q in final demo summary','Held-out target configuration set','Fraction of eligible feature-value pairs represented by the selected suite. Coverage describes configuration features; it is not a prediction of regressions.'],['C in final demo summary','Held-out target runtime data','Selected configurations\' later-release runtime as a fraction of the full target suite runtime.']],[75,165,270])
p('Training detection, coverage, and cost also exist: those are the values NSGA-II uses during search. The final R, Q, and C printed by this comparison script are held-out values. The target data are available because this is a retrospective dataset; they would not be available before a genuinely future release is tested.')

h('3. Core terms')
table([['Term','Simple definition'],['Configuration','One complete combination of VP8 encoder settings.'],['Suite','A selected set of configurations to retest.'],['Transition','A comparison between two adjacent releases.'],['Regression','A configuration becomes more than 5% slower in the newer release under this study\'s definition.'],['Search space','All valid nonempty suites that could be selected.'],['Candidate / genotype','One possible suite / its binary-vector encoding.'],['Fitness and objective','A computable assessment of a candidate / a goal such as high detection.'],['Population','The group of suites the evolutionary search currently maintains.'],['Evaluation','Calculating objectives for one candidate suite.'],['Stochastic run / random seed','A randomized search / a reproducible starting state for its random choices.'],['LLM seed suite','An LLM-proposed starting candidate, distinct from a random-number seed.'],['Baseline','A comparison method used to judge whether an approach adds value.'],['Pareto front','A set of non-dominated candidate tradeoffs in the compared set.'],['Held-out target','A later transition used to assess a suite selected using earlier data.']],[145,365])

h('4. Search space and representation')
p('There are 2,256 eligible VP8 configurations after the project\'s cleaning and matching rules. Every configuration can be included or excluded, yielding 2^2256 - 1 possible nonempty suites. Exhaustively evaluating them is impractical.')
flow(['Configuration: A B C D E F', 'Suite vector:  1 0 1 0 0 1', 'Selected:      A, C, F'])
quote('A one means include that configuration; a zero means leave it out. The vector makes crossover and mutation straightforward.')
h('5. The regression threshold')
p('Relative runtime change = (new runtime / old runtime) - 1. A configuration qualifies as a regression when the increase is greater than 5%. If runtime rises from 100 to 110 seconds, the change is 10%, so it qualifies. A rise to 103 seconds is 3%, so it does not qualify.')
p('The 5% threshold is a practical, computable study choice, not a universal definition. Measurement noise and the threshold can affect labels. The earlier study examined 2% and 10%, but the current 8+32 matrix was not rerun for those thresholds.')

h('6. The fitness function')
p('The search keeps three objectives separate: maximize detection score, maximize feature-value-pair coverage, and minimize measured execution cost.')
sub('Regression recall')
p('Recall = selected qualifying regressions / all qualifying regressions. If there are 10 regressions and the suite includes 3, recall is 0.30 or 30%. If there are no qualifying regressions, recall is undefined, not zero.')
sub('Severity recall')
p('Severity recall is the proportion of total relative slowdown magnitude included by the suite. If slowdowns are 10%, 20%, and 40%, selecting only the last gives severity recall 0.40 / 0.70 = 0.571, while ordinary recall is 1 / 3 = 0.333. It gives larger slowdowns more weight.')
sub('Detection score')
p('Detection score D = 0.5 x recall + 0.5 x severity recall. In the example, D is approximately 0.452. Equal weighting is a transparent design choice; other weights could be justified and tested.')
sub('Feature-value-pair coverage')
p('Coverage Q = distinct observed eligible pairs of feature values covered by the suite / all observed eligible pairs. It encourages breadth across configuration interactions. It does not directly measure fault detection.')
sub('Execution cost')
p('Cost C is the sum of the measured newer-release runtimes for selected configurations. The demo prints C as the selected cost divided by the full target suite cost. This approximates testing cost and does not include all pipeline setup or parallel-execution effects.')
quote('Detection rewards catching known historical slowdowns; pair coverage encourages breadth; cost discourages an impractically expensive suite. We use multiple objectives because these goals conflict.')

h('7. Fitness landscape')
p('A fitness landscape describes how scores change as we alter a suite. Plateaus occur when an added configuration provides no new feature pairs. Discrete jumps occur when adding a configuration catches a regression. Objectives conflict because adding tests can improve detection and coverage while increasing cost. NSGA-II keeps several tradeoffs instead of requiring a single best weighted score.')
h('8. NSGA-II: how the search works')
flow(['40 initial suites -> score detection, coverage and cost', '       -> rank by Pareto dominance -> choose parents', '       -> uniform crossover -> bit-flip mutation', '       -> score offspring -> keep good, diverse suites', '       -> repeat until 640 evaluations -> Pareto front'])
p('A dominates B if A is at least as good on every objective and strictly better on at least one. Non-dominated sorting produces ranks. Crowding distance helps preserve solutions spread across the front. Tournament selection chooses parents; uniform crossover combines their bits; mutation may flip bits. Empty suites are repaired or excluded.')
p('Mutation probability is 0.0004 per bit. Across 2,256 bits, that is roughly 0.9 flips per child on average, not exactly one flip in every child.')
table([['Parameter','Meaning'],['2,256','Eligible configuration positions in each suite.'],['40','Candidate suites in an NSGA-II population.'],['8 + 32','Eight cached LLM suggestions plus 32 random starting suites.'],['320','Evaluation at which the automated preference is introduced.'],['640','Objective evaluations per run, including initial population.'],['30','Search random seeds per method and target transition.'],['13','Target transitions.'],['2,340','13 target transitions x 6 methods x 30 search seeds.']],[120,390])
p('A random seed controls reproducible search randomness. An LLM seed suite is a suggested starting candidate. A run has 640 evaluations; 640 does not mean 640 separate runs or 640 generations.')

h('9. Standard NSGA-II and LLM seeding')
flow(['Standard: 40 random suites -----------------> NSGA-II', 'LLM8:      8 cached LLM suites + 32 random --> NSGA-II', 'Matched:   8 size-matched random + 32 random -> NSGA-II'])
p('Cached prompts included the full eligible configuration universe and permitted prior-transition context, including historical runtime changes and labels. Held-out target outcomes were excluded. The LLM proposed suites; the project fitness code evaluated them. The first proposal from each of eight cached batches was used.')
p('The 30 stochastic seeds repeat the optimizer using fixed cached LLM suggestions for that transition. They do not represent 30 independent LLM responses. A size-matched random control checks whether the suite sizes alone explain the training-front improvement.')
h('10. Baselines')
table([['Method','What it does / why included'],['Random search','Samples random suites throughout; a simple reference for evolutionary search.'],['Coverage-greedy','Makes sampled local additions favoring coverage and low cost; a simple rule-based baseline.'],['Standard NSGA-II','Starts from 40 random suites and evolves a population.'],['LLM8 + NSGA-II','Replaces eight initial random suites with cached LLM suites.'],['Matched random8 + NSGA-II','Uses eight random suites matching the LLM suite sizes.'],['Preference-guided LLM8','Starts like LLM8 and introduces a fixed balanced coverage/cost preference halfway through.']],[155,355])

h('11. Engineer preference')
p('At evaluation 320, the preference-guided run applies a fixed numerical profile representing the choice to balance coverage and cost. Its cost target is 10% of full training-suite cost; coverage and cost savings have equal weights in the preference score. The original fitness objectives remain unchanged. The profile changes how candidates are favored within Pareto ranks.')
flow(['First 320 evaluations -> current Pareto candidates', '  -> balanced coverage/cost preference rule', '  -> continue selection to evaluation 640', '  -> choose a final suite'])
p('The formal 30-run experiment used an automated profile as a repeatable proxy. It was not a multi-engineer study. The LLM did not interpret natural-language feedback or edit suites at this stage. The preference-guided arm selected a different final suite in 386 of 390 paired runs, without establishing a robust held-out recall improvement.')

h('12. Main findings')
table([['Comparison','Defensible interpretation'],['NSGA-II vs random / greedy','Stronger training-front hypervolume on all 9 eligible three-objective transitions after correction.'],['LLM8 vs standard NSGA-II','Stronger training-front hypervolume on all 9 eligible transitions, including the global 54-test correction.'],['LLM8 vs size-matched random8','Stronger training front on all 9 eligible transitions; suite size alone does not explain the observed advantage.'],['Held-out recall','Mixed and often low. No LLM8-versus-standard recall comparison survived the broad 220-test global correction.'],['Preference guidance','Different final suite in 386/390 paired runs, without a robust held-out recall gain.'],['Speed','All formal methods used 640 evaluations; no end-to-end speedup was demonstrated. Cached LLM generation time was excluded.']],[170,340])
sub('Training-front hypervolume')
p('Hypervolume summarizes the quality and spread of the training Pareto front under a fixed normalization and reference point. Higher is better in this comparison. It is not an accuracy percentage. A better training front does not automatically imply better next-release recall.')
sub('Held-out recall example')
p('For target v1.6.1 to v1.7.0, median recall is 0.000 for all four displayed NSGA-based methods. The LLM8-selected suites have median size 21.5 and target cost share about 0.51%; the target has eight qualifying regressions. A zero median does not mean every individual run missed every regression.')

h('13. Statistical terms')
table([['Term','What to say'],['Median','The middle result after sorting runs; it limits the influence of extreme outcomes.'],['Mann-Whitney U','Compares distributions of two groups of stochastic results. Used for NSGA-II versus random and greedy training-front contrasts.'],['Wilcoxon signed-rank','Compares paired run results. Used for relevant NSGA-based contrasts; the held-out script uses paired Wilcoxon for its listed contrasts.'],['p-value','Evidence against a no-difference model under test assumptions; it is not the probability that a method is better.'],['Holm correction','Adjusts for multiple tests to reduce chance findings; a broader correction is more conservative.'],['Vargha-Delaney A12','Effect size: chance a left-hand value is greater than a right-hand value, with ties counting half. For hypervolume, 0.5 is neutral, near 1 favors the left method, and below 0.5 favors the right. Check direction for cost.']],[130,380])
p('Thirty search seeds support stochastic comparisons, but they do not create 30 independent software projects or 30 LLM responses. A median recall of zero does not prove every individual run found zero regressions.')

h('14. Reading slides 5-10')
sub('Slide 5: study design')
p('Each row names one method and its starting population or rule. All methods use the same problem, target transitions, and 640-evaluation budget. 30 x 6 x 13 gives 2,340 search records.')
sub('Slide 6: convergence')
p('The x-axis is objective evaluations; the y-axis is historical training-front hypervolume. Lines are methods; each point is the median of 30 runs for one representative transition. The marker at 320 is where the preference profile begins. Higher HV is better training-front quality, not necessarily higher target recall.')
sub('Slide 7: training-front comparison table')
table([['Column','Interpretation'],['Front contrast','The two methods being compared; left versus right.'],['Within family / 9','Number of significant comparisons across the 9 eligible transitions after within-family correction.'],['Global / 54','Number in that row surviving a broader correction across 54 front tests; each row has only 9 eligible transitions.'],['Median A12','Typical effect direction and strength across transitions. Values below 0.5 favor the right method for higher-is-better hypervolume.']],[155,355])
p('LLM8 vs NSGA-II: 9/9 within and 9/54 globally, A12 approximately 1.0. Preference-guided vs LLM8 has A12 0.223: the difference favors ordinary LLM8 for general training hypervolume. Significant does not automatically mean the left method wins.')
sub('Slide 8: held-out recall table')
p('Each row is a target transition. Columns are methods. Each cell is median held-out recall over 30 runs. Multiply by 100 for a percentage: 0.154 is 15.4%. N/A means no qualifying target regressions. The four transitions without qualifying target regressions are shown as N/A in the corrected deck.')
sub('Slide 9: preference')
p('The objectives remain fixed. At 320, an automated rule favors a balanced coverage/cost tradeoff. It changed the selected suite in 386/390 paired runs but did not establish a robust held-out recall gain.')
sub('Slide 10: conclusion')
p('Standard NSGA-II beat simple baselines on historical fronts. Eight LLM starting suites improved training-front quality, including versus the size-matched random control. Future-transition recall remained mixed and no speedup was established.')

h('15. How to explain low recall')
quote('Held-out recall was low on several transitions. A plausible reason is that the configurations that regress in the next release differ from those that looked risky in the previous transition. The chosen suite also balances detection, coverage, and cost. These are hypotheses, and the study does not prove the cause of every miss.')
p('A follow-up could evaluate a higher detection priority or a larger testing budget, report any added runtime cost, and consider incoming code changes. A modified fitness function might improve results, but historical gains would still need held-out evaluation.')

h('16. Threats to validity')
table([['Type','Examples'],['Internal','Fixed cached LLM responses, stochastic algorithm behavior, the 5% threshold, and runtime measurement noise.'],['External','Results are from VP8 releases and recorded workloads; they may not generalize to other systems or future releases.'],['Construct','Pair coverage is a proxy for breadth; summed runtime approximates cost; historical labels may not predict future regressions; the fixed preference is a proxy for one stated tradeoff.']],[100,410])
h('17. Why 13 target transitions?')
p('Fifteen releases give 14 adjacent release transitions. The first transition supplies historical information for the next, leaving 13 later target transitions under the previous-transition-to-next-transition design.')

h('18. Live search demo')
p('Open PowerShell in the repository folder. The following command runs one target transition and one random seed for standard NSGA-II, LLM8, and automated preference-guided LLM8. It reuses cached suggestions and does not require a live API call:')
flow(['cd "C:\\Users\\Geniu\\OneDrive\\Documents\\ChatGPT\\SBSE 2\\', '  sbse-llm-regression-testing"', '.\\.venv\\Scripts\\python.exe -m experiments.llm8_comparison', '  --output results/live_demo --methods nsga2 llm8_nsga2', '  interactive_llm8_nsga2 --seeds 1 --budget 640', '  --max-transitions 1 --verbose --overwrite'])
p('Enter the cd path and the command as complete lines in PowerShell; the wrapping above is for page layout. The --overwrite flag recomputes existing demo results. Progress lines show evaluation count, front size, and training HV. Final lines show held-out R, Q, C, and local search time. One run is illustrative; statistics use the 30-run matrix.')
p('The command does not pause for a person to enter feedback. The separate command python -m experiments.human_preference_demo now shows representative suites, asks for a preference, and continues the search. Rehearse it on the presentation computer. The corrected raw runs must be included in the submitted repository.')

h('19. Likely questions and answers')
qa=[('Why NSGA-II?','It is a standard multi-objective algorithm that preserves strong and diverse tradeoffs under conflicting goals.'),('Why not test everything?','The practical task is to balance detection and breadth against test execution cost.'),('Why 30 runs?','Search is stochastic; repeated runs show variability and support statistical comparisons.'),('Are there 30 LLM responses?','No. Fixed cached LLM suggestions are reused while optimizer randomness changes.'),('What did the LLM contribute?','Eight starting suites informed by permitted historical context; the same fitness code then scores them.'),('Did LLM seeding help?','Yes on training-front hypervolume versus standard and size-matched random initialization on 9 eligible transitions; held-out recall gains were not consistent.'),('Why include the matched control?','It tests whether the observed training benefit can be explained simply by the sizes of the suggested suites.'),('Why low target recall?','Historical and later regressions can differ, and selected suites balance detection with coverage and cost. These are hypotheses, not proven causes for every miss.'),('Did preference alter the fitness function?','No. It changes which tradeoffs are favored while the same objectives are evaluated.'),('Did the LLM interpret feedback?','No. The study used a fixed numerical preference profile; LLM suggestions were used at initialization.'),('Was the LLM faster?','No speedup was demonstrated. Every formal run used 640 evaluations, and cached LLM generation time was excluded.'),('What does hypervolume mean?','A summary of the quality and spread of a training Pareto front under fixed normalization and reference; it is not recall or accuracy.'),('Why use A12 and Holm?','A12 describes the direction and strength of a tendency; Holm corrects for multiple comparisons.'),('What comes next?','Test multiple independent LLM responses, detection priorities, cost budgets, and incoming code-change information, then measure held-out recall and cost.')]
for q,a in qa:
    sub(q);p(a)
h('20. Five things to memorize')
p('<b>1.</b> Select a practical subset of 2,256 VP8 configurations. <b>2.</b> Maximize historical detection and pair coverage; minimize cost. <b>3.</b> NSGA-II maintains 40 suites using Pareto ranking, selection, crossover, and mutation. <b>4.</b> Six methods, 13 target transitions, 30 search seeds, and 640 evaluations per run. <b>5.</b> LLM8 improved historical training fronts, while held-out recall was mixed and no speedup was established.')
quote('A better historical Pareto front is evidence that seeding helped search on its training objectives; it is not proof that the selected suite consistently catches more regressions in the next release.')

def page(c,doc):
    c.setFont('Arial',8);c.setFillColor(colors.HexColor('#687985'));c.drawString(42,27,'VP8 SBSE | Presentation study guide');c.drawRightString(570,27,str(doc.page))
SimpleDocTemplate(str(OUT),pagesize=(612,792),leftMargin=48,rightMargin=48,topMargin=48,bottomMargin=45,title='VP8 SBSE Presentation Crash Course').build(story,onFirstPage=page,onLaterPages=page)
print(OUT)
