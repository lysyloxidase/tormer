"""TORmer, step 18: a new test set of 34 questions written by hand.

It was written after the step-18 changes of the engine were finished, so that it could not shape them: the direction of
a perturbation taken from the wording, and "by what" questions read only as questions about regulators, kinases or the
text. natural.py to natural5.py are development material by now.
  #1-14   the direction of a perturbation: drugs, absence, cell states, high and low levels;
  #15-24  "by what" questions; #22 and #24 ask about a mechanism, which the graph or the text answers;
  #25-34  questions that must keep their reading; in #33 the rest of the sentence turns round the direction of a
          phrase of the grammar ("rapamycin treatment ... is stopped").
evaluate.py --final reports how many come out right; which ones only with --reveal, once, at the very end.
lf = the expected reading; alt = other readings that are also accepted.
"""

NATURAL6: list[dict] = [
    # the direction of a perturbation
    {'q': 'What happens to S6K1 phosphorylation in cells treated with Torin1?', 'lf': {'intent': 'PERTURB', 'x': 'Torin1', 'dir': 1, 'y': 'S6K1'}},
    {'q': 'What are the consequences of everolimus treatment for 4E-BP1?', 'lf': {'intent': 'PERTURB', 'x': 'everolimus', 'dir': 1, 'y': '4EBP1'}},
    {'q': 'What happens to autophagy once metformin is given?', 'lf': {'intent': 'PERTURB', 'x': 'metformin', 'dir': 1, 'y': 'autophagy'}},
    {'q': 'What breaks down in cells that have lost TSC2?', 'lf': {'intent': 'PERTURB', 'x': 'TSC2', 'dir': -1}},
    {'q': 'What happens to S6K1 when Rheb is absent?', 'lf': {'intent': 'PERTURB', 'x': 'Rheb', 'dir': -1, 'y': 'S6K1'}},
    {'q': 'How does Akt behave in PDK1-deficient cells?', 'lf': {'intent': 'PERTURB', 'x': 'PDK1', 'dir': -1, 'y': 'Akt'}},
    {'q': 'How does ULK1 change when cells face energy stress?', 'lf': {'intent': 'PERTURB', 'x': 'energy_stress', 'dir': 1, 'y': 'ULK1'}},
    {'q': 'What happens to mTORC1 during hypoxia?', 'lf': {'intent': 'PERTURB', 'x': 'hypoxia', 'dir': 1, 'y': 'mTORC1'}},
    {'q': 'What happens to mTORC1 when leucine is abundant?', 'lf': {'intent': 'PERTURB', 'x': 'leucine', 'dir': 1, 'y': 'mTORC1'}},
    {'q': 'What happens to mTORC1 when amino acids are scarce?', 'lf': {'intent': 'PERTURB', 'x': 'amino_acids', 'dir': -1, 'y': 'mTORC1'}},
    {'q': 'What does a dose of rapamycin do to S6K1?', 'lf': {'intent': 'PERTURB', 'x': 'rapamycin', 'dir': 1, 'y': 'S6K1'},
     'alt': [{'intent': 'EFFECT', 'x': 'rapamycin', 'y': 'S6K1'}]},
    {'q': 'What happens to S6K1 when rapamycin is withdrawn?', 'lf': {'intent': 'PERTURB', 'x': 'rapamycin', 'dir': -1, 'y': 'S6K1'}},
    {'q': 'How does AMPK deficiency change mTORC1 signaling?', 'lf': {'intent': 'PERTURB', 'x': 'AMPK', 'dir': -1, 'y': 'mTORC1'}},
    {'q': 'What happens to protein synthesis if mTORC1 is overactive?', 'lf': {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': 1, 'y': 'protein_synthesis'}},
    # "by what" questions
    {'q': 'By what is PI3K turned on?', 'lf': {'intent': 'IN', 'y': 'PI3K', 'filter': 1}},
    {'q': 'By which proteins is mTORC1 inhibited?', 'lf': {'intent': 'IN', 'y': 'mTORC1', 'filter': -1}},
    {'q': 'By whom is the TSC complex switched off?', 'lf': {'intent': 'IN', 'y': 'TSC', 'filter': -1}},
    {'q': 'By what is autophagy promoted?', 'lf': {'intent': 'IN', 'y': 'autophagy', 'filter': 1}},
    {'q': 'By which kinases is Akt phosphorylated?', 'lf': {'intent': 'KINASES', 'y': 'Akt'}},
    {'q': 'Can you tell me by what AMPK is activated?', 'lf': {'intent': 'IN', 'y': 'AMPK', 'filter': 1}},
    {'q': 'By which molecules is GATOR1 regulated?', 'lf': {'intent': 'IN', 'y': 'GATOR1', 'filter': 0}},
    {'q': 'By what mechanism does rapamycin inhibit mTORC1?', 'lf': {'intent': 'TEXT', 'chunk': ['c02']},
     'alt': [{'intent': 'EFFECT', 'x': 'rapamycin', 'y': 'mTORC1'}]},
    {'q': 'By what is 4E-BP1 phosphorylated?', 'lf': {'intent': 'KINASES', 'y': '4EBP1'}},
    {'q': 'By which route does insulin switch on mTORC1?', 'lf': {'intent': 'TEXT', 'chunk': ['c13', 'c15']},
     'alt': [{'intent': 'EFFECT', 'x': 'insulin', 'y': 'mTORC1'}]},
    # questions that must keep their reading
    {'q': 'Which proteins are activated by Rheb?', 'lf': {'intent': 'OUT', 'x': 'Rheb', 'filter': 1}},
    {'q': 'What does TSC2 inhibit?', 'lf': {'intent': 'OUT', 'x': 'TSC2', 'filter': -1}},
    {'q': 'What activates ULK1?', 'lf': {'intent': 'IN', 'y': 'ULK1', 'filter': 1}},
    {'q': 'What happens if Rheb is activated?', 'lf': {'intent': 'PERTURB', 'x': 'Rheb', 'dir': 1}},
    {'q': 'Is mTORC1 activated by Rheb?', 'lf': {'intent': 'YESNO', 'x': 'Rheb', 'claim': 1, 'y': 'mTORC1'}},
    {'q': 'How does rapamycin inhibit mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'rapamycin', 'y': 'mTORC1'}},
    {'q': 'What happens to Akt when PTEN is lost?', 'lf': {'intent': 'PERTURB', 'x': 'PTEN', 'dir': -1, 'y': 'Akt'}},
    {'q': 'Why does rapamycin need FKBP12?', 'lf': {'intent': 'TEXT', 'chunk': ['c02']}},
    {'q': 'What happens to mTORC1 after rapamycin treatment is stopped?', 'lf': {'intent': 'PERTURB', 'x': 'rapamycin', 'dir': -1, 'y': 'mTORC1'}},
    {'q': 'How is mTORC1 kept in check by PRAS40?', 'lf': {'intent': 'EFFECT', 'x': 'PRAS40', 'y': 'mTORC1'}},
]
for _n, _t in enumerate(NATURAL6, 1):
    _t['n'], _t['split'] = _n, 'test6'
