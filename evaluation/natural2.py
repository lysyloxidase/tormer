"""TORmer, step 13: a new test set of 80 questions written by hand, with the logical form each should be read as.

It was written after the extra question frames (grammar_extra.py) were finished, so that it could not shape them.
From now on the 80 questions of natural.py are development material: we have looked at them many times. These 80
are the test: evaluate.py reports only how many of them the model reads correctly, and lists the questions it
got wrong only with --reveal, which you use once, at the very end.
lf = the expected reading; alt = other readings that are also accepted.
"""

NATURAL2: list[dict] = [
    # how one element acts on another
    {'q': 'How does LKB1 influence mTORC1 signaling?', 'lf': {'intent': 'EFFECT', 'x': 'LKB1', 'y': 'mTORC1'}},
    {'q': 'Explain the effect of PTEN on Akt activity.', 'lf': {'intent': 'EFFECT', 'x': 'PTEN', 'y': 'Akt'}},
    {'q': 'In what way does Torin1 act on mTORC2?', 'lf': {'intent': 'EFFECT', 'x': 'Torin1', 'y': 'mTORC2'}},
    {'q': 'how does arginine get its signal to mTORC1', 'lf': {'intent': 'EFFECT', 'x': 'arginine', 'y': 'mTORC1'}},
    {'q': 'What does GATOR1 do to the Rag GTPases?', 'lf': {'intent': 'EFFECT', 'x': 'GATOR1', 'y': 'Rag'}},
    {'q': 'Could you explain how insulin ends up inhibiting the TSC complex?', 'lf': {'intent': 'EFFECT', 'x': 'insulin', 'y': 'TSC'}},
    {'q': "What's the connection between hypoxia and REDD1?", 'lf': {'intent': 'EFFECT', 'x': 'hypoxia', 'y': 'REDD1'},
     'alt': [{'intent': 'EFFECT', 'x': 'REDD1', 'y': 'hypoxia'}]},
    {'q': 'How do growth factors affect lipid synthesis?', 'lf': {'intent': 'EFFECT', 'x': 'growth_factors', 'y': 'lipid_synthesis'}},
    {'q': 'What influence does TNFα have on the TSC complex?', 'lf': {'intent': 'EFFECT', 'x': 'TNFa', 'y': 'TSC'}},
    {'q': 'Through which steps does mTORC1 reach TFEB?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'TFEB'}},
    {'q': 'How does S6K1 feed back on IRS1?', 'lf': {'intent': 'EFFECT', 'x': 'S6K1', 'y': 'IRS1'}},
    {'q': 'How is ribosome biogenesis driven by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'ribosome_biogenesis'}},
    # what happens when something goes up or down
    {'q': 'What happens to TFEB when mTORC1 is switched off?', 'lf': {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': -1, 'y': 'TFEB'}},
    {'q': 'What would happen to autophagy if ULK1 were deleted?', 'lf': {'intent': 'PERTURB', 'x': 'ULK1', 'dir': -1, 'y': 'autophagy'}},
    {'q': 'What are the effects of Torin1 treatment?', 'lf': {'intent': 'PERTURB', 'x': 'Torin1', 'dir': 1},
     'alt': [{'intent': 'OUT', 'x': 'Torin1', 'filter': 0}]},
    {'q': 'Suppose a cell lacks LKB1. What changes?', 'lf': {'intent': 'PERTURB', 'x': 'LKB1', 'dir': -1}},
    {'q': 'How does loss of Sestrin2 affect mTORC1 activity?', 'lf': {'intent': 'PERTURB', 'x': 'Sestrin2', 'dir': -1, 'y': 'mTORC1'}},
    {'q': 'What happens in cells where PTEN is deleted?', 'lf': {'intent': 'PERTURB', 'x': 'PTEN', 'dir': -1}},
    {'q': 'If glucose runs low, what happens to AMPK?', 'lf': {'intent': 'PERTURB', 'x': 'glucose', 'dir': -1, 'y': 'AMPK'}},
    {'q': 'What does too much leucine do to autophagy?', 'lf': {'intent': 'PERTURB', 'x': 'leucine', 'dir': 1, 'y': 'autophagy'}},
    {'q': "What's the consequence of knockign down Raptor?", 'lf': {'intent': 'PERTURB', 'x': 'Raptor', 'dir': -1}},
    {'q': 'What happens to S6K1 phosphorylation under hypoxia?', 'lf': {'intent': 'PERTURB', 'x': 'hypoxia', 'dir': 1, 'y': 'S6K1'}},
    {'q': 'When cholesterol builds up in the lysosome, how does mTORC1 respond?', 'lf': {'intent': 'PERTURB', 'x': 'cholesterol', 'dir': 1, 'y': 'mTORC1'}},
    {'q': 'what happens if you block PI3K', 'lf': {'intent': 'PERTURB', 'x': 'PI3K', 'dir': -1}},
    # yes or no
    {'q': 'Does ERK inhibit the TSC complex?', 'lf': {'intent': 'YESNO', 'x': 'ERK', 'claim': -1, 'y': 'TSC'}},
    {'q': 'Is ULK1 phosphorylated and activated by AMPK?', 'lf': {'intent': 'YESNO', 'x': 'AMPK', 'claim': 1, 'y': 'ULK1'}},
    {'q': 'Can metformin suppress mTORC1?', 'lf': {'intent': 'YESNO', 'x': 'metformin', 'claim': -1, 'y': 'mTORC1'}},
    {'q': 'Is it right that Rheb activates mTORC2?', 'lf': {'intent': 'YESNO', 'x': 'Rheb', 'claim': 1, 'y': 'mTORC2'}},
    {'q': 'Does arginine have anything to do with CASTOR1?', 'lf': {'intent': 'YESNO', 'x': 'arginine', 'claim': 0, 'y': 'CASTOR1'}},
    {'q': 'is FOXO inhibited by Akt', 'lf': {'intent': 'YESNO', 'x': 'Akt', 'claim': -1, 'y': 'FOXO'}},
    {'q': 'Do amino acids activate the Rag GTPases?', 'lf': {'intent': 'YESNO', 'x': 'amino_acids', 'claim': 1, 'y': 'Rag'}},
    {'q': 'Does p53 raise PTEN expression?', 'lf': {'intent': 'YESNO', 'x': 'p53', 'claim': 1, 'y': 'PTEN'}},
    # what acts on an element
    {'q': 'What inhibits ULK1?', 'lf': {'intent': 'IN', 'y': 'ULK1', 'filter': -1}},
    {'q': 'What activates S6K1?', 'lf': {'intent': 'IN', 'y': 'S6K1', 'filter': 1}},
    {'q': 'Which drugs target mTORC1?', 'lf': {'intent': 'IN', 'y': 'mTORC1', 'filter': 0, 'type': 'drug'}},
    {'q': 'What switches off TFEB?', 'lf': {'intent': 'IN', 'y': 'TFEB', 'filter': -1}},
    {'q': 'What are the inputs to the TSC complex?', 'lf': {'intent': 'IN', 'y': 'TSC', 'filter': 0}},
    {'q': 'Which components gather at the lysosome?', 'lf': {'intent': 'IN', 'y': 'lysosome', 'filter': 0}},
    {'q': 'what turns GATOR2 off', 'lf': {'intent': 'IN', 'y': 'GATOR2', 'filter': -1}},
    {'q': 'Which molecules feed into AMPK?', 'lf': {'intent': 'IN', 'y': 'AMPK', 'filter': 0}},
    # questions the text passages answer
    {'q': 'Why is Torin1 a stronger inhibitor than rapamycin?', 'lf': {'intent': 'TEXT', 'chunk': ['c60', 'c58']}},
    {'q': 'Why does FLCN act as a GAP and still favor mTORC1 activation?', 'lf': {'intent': 'TEXT', 'chunk': ['c29']}},
    {'q': 'Why does glutamine not need the Rag GTPases?', 'lf': {'intent': 'TEXT', 'chunk': ['c30']}},
    {'q': 'How does a cell decide where mTORC1 sits?', 'lf': {'intent': 'TEXT', 'chunk': ['c21', 'c72', 'c08']}},
    {'q': 'Why do patients on everolimus have smaller SEGA tumors?', 'lf': {'intent': 'TEXT', 'chunk': ['c63']}},
    {'q': 'Why does prolonged rapamycin treatment affect Akt?', 'lf': {'intent': 'TEXT', 'chunk': ['c12']}},
    {'q': 'What did the lifespan experiment in mice show?', 'lf': {'intent': 'TEXT', 'chunk': ['c61']}},
    {'q': 'How do the two Akt phosphorylations work together?', 'lf': {'intent': 'TEXT', 'chunk': ['c14']}},
    # what an element acts on
    {'q': 'What does AMPK swich on?', 'lf': {'intent': 'OUT', 'x': 'AMPK', 'filter': 1}},
    {'q': 'What is the job of Raptor?', 'lf': {'intent': 'OUT', 'x': 'Raptor', 'filter': 0}},
    {'q': 'Which processes does mTORC2 control?', 'lf': {'intent': 'OUT', 'x': 'mTORC2', 'filter': 0}},
    {'q': 'What does PTEN do?', 'lf': {'intent': 'OUT', 'x': 'PTEN', 'filter': 0}},
    {'q': 'What does TFEB promote?', 'lf': {'intent': 'OUT', 'x': 'TFEB', 'filter': 1}},
    {'q': 'What does GSK3 act on in this pathway?', 'lf': {'intent': 'OUT', 'x': 'GSK3', 'filter': 0}},
    # what something is
    {'q': 'What is PRAS40?', 'lf': {'intent': 'DEFINE', 'x': 'PRAS40'}},
    {'q': 'Can you describe the Rag GTPases?', 'lf': {'intent': 'DEFINE', 'x': 'Rag'}},
    {'q': 'tell me something about everolimus', 'lf': {'intent': 'DEFINE', 'x': 'everolimus'}},
    {'q': 'SLC38A9 - what is it?', 'lf': {'intent': 'DEFINE', 'x': 'SLC38A9'}},
    {'q': 'Never heard of KICSTOR. What is that?', 'lf': {'intent': 'DEFINE', 'x': 'KICSTOR'}},
    # outside the pathway
    {'q': "What's a good recipe for pancakes?", 'lf': {'intent': 'OOD'}},
    {'q': 'How far is the Moon from Earth?', 'lf': {'intent': 'OOD'}},
    {'q': "Translate 'good morning' into Spanish.", 'lf': {'intent': 'OOD'}},
    {'q': 'Who painted the Mona Lisa?', 'lf': {'intent': 'OOD'}},
    # parts, places, sites, kinases, diseases
    {'q': 'What proteins does the TSC complex contain?', 'lf': {'intent': 'PARTS', 'x': 'TSC'}},
    {'q': 'What is mTORC1 composed of?', 'lf': {'intent': 'PARTS', 'x': 'mTORC1'}},
    {'q': 'list the parts of mTORC2', 'lf': {'intent': 'PARTS', 'x': 'mTORC2'}},
    {'q': 'Where can I find the Rag GTPases inside a cell?', 'lf': {'intent': 'WHERE', 'x': 'Rag'}},
    {'q': 'Where is Ragulator anchored?', 'lf': {'intent': 'WHERE', 'x': 'Ragulator'}},
    {'q': 'Where is the TSC complex found?', 'lf': {'intent': 'WHERE', 'x': 'TSC'}},
    {'q': 'What causes Birt-Hogg-Dubé syndrome?', 'lf': {'intent': 'DIS', 'x': 'BHD'}},
    {'q': 'Which drugs help patients with tuberous sclerosis?', 'lf': {'intent': 'DIS', 'x': 'tuberous_sclerosis'}},
    {'q': 'How is cancer connected to this pathway?', 'lf': {'intent': 'DIS', 'x': 'cancer'}},
    {'q': 'Which complex contains Rictor?', 'lf': {'intent': 'PARTOF', 'x': 'Rictor'}},
    {'q': 'Is TBC1D7 a subunit of some complex?', 'lf': {'intent': 'PARTOF', 'x': 'TBC1D7'}},
    {'q': 'On which residue does AMPK phosphorylate Raptor?', 'lf': {'intent': 'SITE', 'x': 'AMPK', 'y': 'Raptor'}},
    {'q': 'Which site of 4E-BP1 does mTORC1 phosphorylate?', 'lf': {'intent': 'SITE', 'x': 'mTORC1', 'y': '4EBP1'}},
    {'q': 'What are the substrates of mTORC2?', 'lf': {'intent': 'SUBSTR', 'x': 'mTORC2'}},
    {'q': 'Which proteins does RSK phosphorylate?', 'lf': {'intent': 'SUBSTR', 'x': 'RSK'}},
    {'q': 'Which kinases phosphorylate TSC2?', 'lf': {'intent': 'KINASES', 'y': 'TSC2'}},
    {'q': 'Who phosphorylates 4E-BP1?', 'lf': {'intent': 'KINASES', 'y': '4EBP1'}},
]
for _n, _t in enumerate(NATURAL2, 1):
    _t['n'], _t['split'] = _n, 'test2'
