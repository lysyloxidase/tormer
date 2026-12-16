"""TORmer, step 14: a fresh test for the search, 20 questions written by hand that a text passage answers, with the
passages that count as right. It was written after the change to the search had been chosen (on questions from
the training data and on the hand-written sets, which are development material), so it could not shape it.
check_search.py reports how many of them get a right passage first; --reveal lists the others.
"""

NATURAL3: list[dict] = [
    {'q': "Why can't rapamycin on its own block mTOR?", 'chunk': ['c02']},
    {'q': 'How do PRAS40 and insulin relate?', 'chunk': ['c06']},
    {'q': 'Why does mTOR activity keep itself going through DEPTOR?', 'chunk': ['c07']},
    {'q': 'What two conditions does mTORC1 need before it becomes fully active?', 'chunk': ['c08']},
    {'q': 'How does PIP3 switch on mTORC2?', 'chunk': ['c11']},
    {'q': 'What makes the TSC complex act as a brake?', 'chunk': ['c16']},
    {'q': 'In which shape do the Rag GTPases function?', 'chunk': ['c22']},
    {'q': 'Without Ragulator, what happens to amino acid signaling?', 'chunk': ['c23']},
    {'q': 'How is methionine sensed by the pathway?', 'chunk': ['c27']},
    {'q': 'How does cholesterol talk to mTORC1?', 'chunk': ['c31']},
    {'q': 'Why does long starvation keep mTORC1 off?', 'chunk': ['c32', 'c71']},
    {'q': 'What does LKB1 have to do with energy sensing?', 'chunk': ['c33', 'c74']},
    {'q': 'How does DNA damage end up lowering mTORC1 activity?', 'chunk': ['c37']},
    {'q': 'Why does S6K1 inhibit eEF2K?', 'chunk': ['c41']},
    {'q': 'How is purine production linked to mTORC1?', 'chunk': ['c44']},
    {'q': 'Why does blocking mTORC1 sometimes increase Akt activity?', 'chunk': ['c56', 'c53', 'c54']},
    {'q': 'What happened to mice lacking S6K1 on a fatty diet?', 'chunk': ['c57']},
    {'q': 'Which functions of mTORC1 does rapamycin fail to block?', 'chunk': ['c58', 'c60']},
    {'q': 'What did rapamycin do for patients with lymphangioleiomyomatosis?', 'chunk': ['c64']},
    {'q': 'Why is the lysosome more than a place of digestion?', 'chunk': ['c72']},
]
for _n, _t in enumerate(NATURAL3, 1):
    _t['n'] = _n
