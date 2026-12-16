"""TORmer, steps 15 and 16: a new test set of 60 questions written by hand.

It was written after the passive questions of the generator (step 15) and the trained search (step 16) were
finished, so that it could not shape them. natural.py, natural2.py and natural3.py are development material by now.
  #1-40   effect questions in the passive ("How is Y driven by X?", also with verbs that are in no list of the
          grammar), questions that look alike but mean something else (a perturbation, a yes/no question, a list of
          activators, a site, a question for the text), and two effect questions in the active voice;
  #41-60  questions for the text, each with the passages that answer it (for the trained search).
evaluate.py --final reports how many come out right; which ones only with --reveal, once, at the very end.
check_search.py does the same for the passages of #41-60 and the questions for the text in #1-40.
lf = the expected reading; alt = other readings that are also accepted.
"""

NATURAL4: list[dict] = [
    # effect questions in the passive
    {'q': 'How is S6K1 activated by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'S6K1'}},
    {'q': 'How is autophagy held in check by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'autophagy'}},
    {'q': 'How is the TSC complex switched off by Akt?', 'lf': {'intent': 'EFFECT', 'x': 'Akt', 'y': 'TSC'}},
    {'q': 'How are the Rag GTPases kept inactive by GATOR1?', 'lf': {'intent': 'EFFECT', 'x': 'GATOR1', 'y': 'Rag'}},
    {'q': 'In what way is ULK1 controlled by AMPK?', 'lf': {'intent': 'EFFECT', 'x': 'AMPK', 'y': 'ULK1'}},
    {'q': 'How is mTORC1 dialed down by AMPK?', 'lf': {'intent': 'EFFECT', 'x': 'AMPK', 'y': 'mTORC1'}},
    {'q': 'How does GATOR2 get inhibited by Sestrin2?', 'lf': {'intent': 'EFFECT', 'x': 'Sestrin2', 'y': 'GATOR2'}},
    {'q': 'How is lipid synthesis promoted by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'lipid_synthesis'}},
    {'q': 'How exactly is 4E-BP1 inhibited by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': '4EBP1'}},
    {'q': 'How is Rheb regulated by the TSC complex?', 'lf': {'intent': 'EFFECT', 'x': 'TSC', 'y': 'Rheb'}},
    {'q': 'how is Akt activated by mTORC2', 'lf': {'intent': 'EFFECT', 'x': 'mTORC2', 'y': 'Akt'}},
    {'q': 'How is mTORC1 turned on by amino acids?', 'lf': {'intent': 'EFFECT', 'x': 'amino_acids', 'y': 'mTORC1'}},
    {'q': 'How is TFEB held back by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'TFEB'}},
    {'q': 'How is IRS1 suppressed by S6K1?', 'lf': {'intent': 'EFFECT', 'x': 'S6K1', 'y': 'IRS1'}},
    {'q': 'Explain how protein synthesis is stimulated by mTORC1.', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'protein_synthesis'}},
    {'q': 'How is glycolysis ramped up by mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'glycolysis'}},
    {'q': 'How is GATOR1 restrained by GATOR2?', 'lf': {'intent': 'EFFECT', 'x': 'GATOR2', 'y': 'GATOR1'}},
    {'q': 'How is mTORC2 switched on by growth factors?', 'lf': {'intent': 'EFFECT', 'x': 'growth_factors', 'y': 'mTORC2'}},
    {'q': 'How is the TSC complex weakened by IKKβ?', 'lf': {'intent': 'EFFECT', 'x': 'IKKb', 'y': 'TSC'}},
    {'q': 'How is mTORC1 inhibted by rapamycin?', 'lf': {'intent': 'EFFECT', 'x': 'rapamycin', 'y': 'mTORC1'}},
    {'q': 'How is PIP3 removed by PTEN?', 'lf': {'intent': 'EFFECT', 'x': 'PTEN', 'y': 'PIP3'}},
    # what happens when something goes up or down
    {'q': 'How is S6K1 affected by loss of mTORC1?', 'lf': {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': -1, 'y': 'S6K1'}},
    {'q': 'What happens to autophagy if mTORC1 is blocked?', 'lf': {'intent': 'PERTURB', 'x': 'mTORC1', 'dir': -1, 'y': 'autophagy'}},
    {'q': 'How does Akt respond to PTEN deletion?', 'lf': {'intent': 'PERTURB', 'x': 'PTEN', 'dir': -1, 'y': 'Akt'}},
    {'q': 'What happens to AMPK when LKB1 is knocked out?', 'lf': {'intent': 'PERTURB', 'x': 'LKB1', 'dir': -1, 'y': 'AMPK'}},
    {'q': 'How is mTORC1 affected by an excess of leucine?', 'lf': {'intent': 'PERTURB', 'x': 'leucine', 'dir': 1, 'y': 'mTORC1'}},
    {'q': 'How is GATOR1 influenced by overexpression of GATOR2?', 'lf': {'intent': 'PERTURB', 'x': 'GATOR2', 'dir': 1, 'y': 'GATOR1'}},
    # yes or no
    {'q': 'Is S6K1 activated by mTORC1?', 'lf': {'intent': 'YESNO', 'x': 'mTORC1', 'claim': 1, 'y': 'S6K1'}},
    {'q': 'Is AMPK inhibited by LKB1?', 'lf': {'intent': 'YESNO', 'x': 'LKB1', 'claim': -1, 'y': 'AMPK'}},
    {'q': 'Is the TSC complex blocked by ERK?', 'lf': {'intent': 'YESNO', 'x': 'ERK', 'claim': -1, 'y': 'TSC'}},
    {'q': 'Does Rheb get switched on by mTORC1?', 'lf': {'intent': 'YESNO', 'x': 'mTORC1', 'claim': 1, 'y': 'Rheb'}},
    # lists of activators and inhibitors
    {'q': 'What is mTORC1 inhibited by?', 'lf': {'intent': 'IN', 'y': 'mTORC1', 'filter': -1}},
    {'q': 'By what is AMPK activated?', 'lf': {'intent': 'IN', 'y': 'AMPK', 'filter': 1}},
    {'q': 'What is the TSC complex regulated by?', 'lf': {'intent': 'IN', 'y': 'TSC', 'filter': 0}},
    # the same in the active voice
    {'q': 'How does mTORC1 drive ribosome biogenesis?', 'lf': {'intent': 'EFFECT', 'x': 'mTORC1', 'y': 'ribosome_biogenesis'}},
    {'q': 'How does hypoxia hold back mTORC1?', 'lf': {'intent': 'EFFECT', 'x': 'hypoxia', 'y': 'mTORC1'}},
    # "why" with "by": questions for the text
    {'q': 'Why is mTORC2 not inhibited by short rapamycin treatment?', 'lf': {'intent': 'TEXT', 'chunk': ['c09', 'c69']}},
    {'q': 'Why is Sestrin2 induced by ATF4 during starvation?', 'lf': {'intent': 'TEXT', 'chunk': ['c32']}},
    # sites and kinases
    {'q': 'At which residue is TFEB phosphorylated by mTORC1?', 'lf': {'intent': 'SITE', 'x': 'mTORC1', 'y': 'TFEB'}},
    {'q': 'What is ULK1 phosphorylated by?', 'lf': {'intent': 'KINASES', 'y': 'ULK1'}},
    # questions for the text, with the passages that answer them
    {'q': 'What did temsirolimus achieve in patients with advanced kidney cancer?', 'lf': {'intent': 'TEXT', 'chunk': ['c66']}},
    {'q': 'What do patients with Birt-Hogg-Dubé syndrome develop?', 'lf': {'intent': 'TEXT', 'chunk': ['c68']}},
    {'q': 'Why are mutations in DEPDC5 linked to epilepsy?', 'lf': {'intent': 'TEXT', 'chunk': ['c67']}},
    {'q': 'Why does phosphorylated FOXO stay in the cytoplasm?', 'lf': {'intent': 'TEXT', 'chunk': ['c49']}},
    {'q': 'Why does Rheb stay active in tuberous sclerosis?', 'lf': {'intent': 'TEXT', 'chunk': ['c62']}},
    {'q': 'What usually keeps the PI3K-Akt-mTOR route switched on in cancer?', 'lf': {'intent': 'TEXT', 'chunk': ['c65']}},
    {'q': 'Why must proteins, lipids and nucleotides be made together for a cell to grow?', 'lf': {'intent': 'TEXT', 'chunk': ['c73']}},
    {'q': 'Why does phosphorylated 4E-BP1 let go of eIF4E?', 'lf': {'intent': 'TEXT', 'chunk': ['c40']}},
    {'q': 'How does Raptor help mTORC1 find its substrates?', 'lf': {'intent': 'TEXT', 'chunk': ['c05', 'c04']}},
    {'q': 'Why do so many different signals converge on the TSC complex?', 'lf': {'intent': 'TEXT', 'chunk': ['c70', 'c16']}},
    {'q': 'Why can GATOR1 not do its job without KICSTOR?', 'lf': {'intent': 'TEXT', 'chunk': ['c24']}},
    {'q': 'Why does Sestrin2 let go of GATOR2 when leucine is around?', 'lf': {'intent': 'TEXT', 'chunk': ['c25']}},
    {'q': 'Why is CASTOR1 called an arginine sensor?', 'lf': {'intent': 'TEXT', 'chunk': ['c26']}},
    {'q': 'Besides moving amino acids, what does SLC38A9 do?', 'lf': {'intent': 'TEXT', 'chunk': ['c28']}},
    {'q': 'Why does metformin weaken mTORC1 signaling?', 'lf': {'intent': 'TEXT', 'chunk': ['c35']}},
    {'q': 'Why can hypoxia not switch mTORC1 off in cells lacking TSC1 and TSC2?', 'lf': {'intent': 'TEXT', 'chunk': ['c36']}},
    {'q': 'Why does the phosphorylation of ULK1 at Ser757 by mTORC1 matter for AMPK?', 'lf': {'intent': 'TEXT', 'chunk': ['c38']}},
    {'q': 'Why is the inhibition of GSK3 by Akt historically important?', 'lf': {'intent': 'TEXT', 'chunk': ['c51']}},
    {'q': 'Why is mTORC2 important for the actin cytoskeleton?', 'lf': {'intent': 'TEXT', 'chunk': ['c52', 'c10']}},
    {'q': 'Why does S6K1 acting on Rictor weaken Akt?', 'lf': {'intent': 'TEXT', 'chunk': ['c55']}},
]
for _n, _t in enumerate(NATURAL4, 1):
    _t['n'], _t['split'] = _n, 'test4'
