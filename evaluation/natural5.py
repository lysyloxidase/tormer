"""TORmer, step 17: a new test set of 50 questions written by hand.

It was written after the step-17 changes were first finished, so that it could not shape them. Afterwards, on
development material only (check_text.py), the "by what" questions were taken out of the generator again: teaching them
moved the errors to "What is activated by X?". #23-30 therefore measure a known limitation. natural.py to natural4.py
are development material by now.
  #1-12   questions that ask why, often with a perturbation or a negation in them (questions for the text);
  #13-22  effect questions in the passive, with phrases from the new list and with phrases that are in no list;
  #23-30  "by what" questions: the activators or inhibitors of something;
  #31-42  questions that look alike but mean something else (they must keep their reading);
  #43-50  questions for the text without "why": the kind that step 17 did not fix (to measure how often they go wrong).
evaluate.py --final reports how many come out right; which ones only with --reveal, once, at the very end.
lf = the expected reading; alt = other readings that are also accepted.
"""

NATURAL5: list[dict] = [
    # questions that ask why
    {'q': 'Why does phosphorylated Lipin1 no longer block SREBP?', 'lf': {'intent': 'TEXT', 'chunk': ['c43']}},
    {'q': 'Why does Rheb remain active once insulin has acted on the TSC complex?', 'lf': {'intent': 'TEXT', 'chunk': ['c15']}},
    {'q': 'Why can GSK3 strengthen the TSC complex only when AMPK has phosphorylated TSC2 first?', 'lf': {'intent': 'TEXT', 'chunk': ['c19']}},
    {'q': 'How come TNFα ends up raising mTORC1 activity?', 'lf': {'intent': 'TEXT', 'chunk': ['c20']}},
    {'q': 'Why does mTORC1 relieve the action of LARP1?', 'lf': {'intent': 'TEXT', 'chunk': ['c42']}},
    {'q': "Why can't cells without LKB1 activate AMPK under energy stress?", 'lf': {'intent': 'TEXT', 'chunk': ['c74', 'c33']}},
    {'q': "Why doesn't glutamine need the Rag GTPases to activate mTORC1?", 'lf': {'intent': 'TEXT', 'chunk': ['c30']}},
    {'q': 'Why is FLCN an unusual GAP?', 'lf': {'intent': 'TEXT', 'chunk': ['c29']}},
    {'q': 'Why does starving a cell lower protein synthesis?', 'lf': {'intent': 'TEXT', 'chunk': ['c71', 'c03']}},
    {'q': 'Why is DEPTOR degraded when mTOR is active?', 'lf': {'intent': 'TEXT', 'chunk': ['c07']}},
    {'q': 'Why is GDP-bound Rheb unable to switch mTORC1 on?', 'lf': {'intent': 'TEXT', 'chunk': ['c17']}},
    {'q': 'Why does active mTORC1 increase glycolysis?', 'lf': {'intent': 'TEXT', 'chunk': ['c45']}},
    # effect questions in the passive
    {'q': 'How is PDCD4 removed by S6K1?', 'lf': {'intent': 'EFFECT', 'x': 'S6K1', 'y': 'PDCD4'}},
    {'q': 'How is DEPTOR degraded by mTOR?', 'lf': {'intent': 'EFFECT', 'x': 'mTOR', 'y': 'DEPTOR'}},
    {'q': 'How is ULK1 kept inactive by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'ULK1'}},
    {'q': 'How is the TSC complex kept in check by ERK?', 'lf': {'intent': 'EFFECT', 'x': 'ERK', 'y': 'TSC'}},
    {'q': 'How is eEF2K held in check by S6K1?', 'lf': {'intent': 'EFFECT', 'x': 'S6K1', 'y': 'eEF2K'}},
    {'q': 'How is glycolysis turned up by HIF-1α?', 'lf': {'intent': 'EFFECT', 'x': 'HIF1a', 'y': 'glycolysis'}},
    {'q': 'How is mTORC1 dialed down by hypoxia?', 'lf': {'intent': 'EFFECT', 'x': 'hypoxia', 'y': 'mTORC1'}},
    {'q': 'How is GATOR2 kept quiet by CASTOR1?', 'lf': {'intent': 'EFFECT', 'x': 'CASTOR1', 'y': 'GATOR2'}},
    {'q': 'How is autophagy reined in by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'autophagy'}},
    {'q': 'How is Akt fired up by PDK1?', 'lf': {'intent': 'EFFECT', 'x': 'PDK1', 'y': 'Akt'}},
    # "by what" questions
    {'q': 'By what is mTORC2 activated?', 'lf': {'intent': 'IN', 'y': 'mTORC2', 'filter': 1}},
    {'q': 'By which kinases is TSC2 inhibited?', 'lf': {'intent': 'IN', 'y': 'TSC2', 'filter': -1}},
    {'q': 'By what is the TSC complex activated?', 'lf': {'intent': 'IN', 'y': 'TSC', 'filter': 1}},
    {'q': 'By whom is Rheb regulated?', 'lf': {'intent': 'IN', 'y': 'Rheb', 'filter': 0}},
    {'q': 'By which molecules is GATOR2 inhibited?', 'lf': {'intent': 'IN', 'y': 'GATOR2', 'filter': -1}},
    {'q': 'By what is ULK1 switched on?', 'lf': {'intent': 'IN', 'y': 'ULK1', 'filter': 1}},
    {'q': 'By which proteins is AMPK held back?', 'lf': {'intent': 'IN', 'y': 'AMPK', 'filter': -1}},
    {'q': 'By what is S6K1 activated?', 'lf': {'intent': 'IN', 'y': 'S6K1', 'filter': 1}},
    # questions that look alike but mean something else
    {'q': 'What is mTORC2 activated by?', 'lf': {'intent': 'IN', 'y': 'mTORC2', 'filter': 1}},
    {'q': 'What is activated by AMPK?', 'lf': {'intent': 'OUT', 'x': 'AMPK', 'filter': 1}},
    {'q': 'What gets inhibited by Akt?', 'lf': {'intent': 'OUT', 'x': 'Akt', 'filter': -1}},
    {'q': 'What happens to protein synthesis when mTORC1 is removed?', 'lf': {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': -1, 'y': 'protein_synthesis'}},
    {'q': 'What happens in cells lacking PTEN?', 'lf': {'intent': 'PERTURB', 'x': 'PTEN', 'dir': -1}},
    {'q': 'Is ULK1 activated by AMPK?', 'lf': {'intent': 'YESNO', 'x': 'AMPK', 'claim': 1, 'y': 'ULK1'}},
    {'q': 'How does Rheb activate mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'Rheb', 'y': 'mTORC1'}},
    {'q': 'How does AMPK shut down mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'AMPK', 'y': 'mTORC1'}},
    {'q': 'Which kinase phosphorylates S6K1?', 'lf': {'intent': 'KINASES', 'y': 'S6K1'}},
    {'q': 'Where is the TSC complex located?', 'lf': {'intent': 'WHERE', 'x': 'TSC'}},
    {'q': 'What happens to S6K1 if Rheb is overexpressed?', 'lf': {'intent': 'PERTURB', 'x': 'Rheb', 'dir': 1, 'y': 'S6K1'}},
    {'q': 'Does Torin1 inhibit mTORC2?', 'lf': {'intent': 'YESNO', 'x': 'Torin1', 'claim': -1, 'y': 'mTORC2'}},
    # questions for the text without "why"
    {'q': 'What did the placebo-controlled trial of everolimus in tuberous sclerosis show?', 'lf': {'intent': 'TEXT', 'chunk': ['c63']}},
    {'q': 'What happened to the lifespan of old mice given rapamycin?', 'lf': {'intent': 'TEXT', 'chunk': ['c61']}},
    {'q': 'Which RNA polymerase is freed when mTORC1 phosphorylates MAF1?', 'lf': {'intent': 'TEXT', 'chunk': ['c42']}},
    {'q': 'In which lung disease was rapamycin tested?', 'lf': {'intent': 'TEXT', 'chunk': ['c64']}},
    {'q': 'What is special about the way glutamine reaches mTORC1?', 'lf': {'intent': 'TEXT', 'chunk': ['c30']}},
    {'q': 'Which part of TSC2 speeds up GTP hydrolysis on Rheb?', 'lf': {'intent': 'TEXT', 'chunk': ['c16']}},
    {'q': 'Through which factors does mTORC1 build new mitochondria?', 'lf': {'intent': 'TEXT', 'chunk': ['c46']}},
    {'q': 'What else is the lysosome besides a place of digestion?', 'lf': {'intent': 'TEXT', 'chunk': ['c72']}},
]
for _n, _t in enumerate(NATURAL5, 1):
    _t['n'], _t['split'] = _n, 'test5'
