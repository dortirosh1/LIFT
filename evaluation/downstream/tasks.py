"""The paper's OLMES benchmark groups: tag -> (OLMES task or suite names, options).

`run.py --suite paper` runs the twelve groups of the paper's downstream table (one output subdirectory
per tag); `--suite all` adds the groups reported only in the appendix or excluded from the averages.
"""

BENCH = {
    "core9": (["core_9mcqa::olmes"], {}),  # 5-shot mc+rc, nine tasks (the MC column uses eight, no BoolQ)
    "mmlu_rc": (["mmlu:rc::olmes"], {}),  # 5-shot, 57 subjects
    "basic_skills": (["basic_skills::olmes"], {}),  # 5-shot mc+rc, six skills
    "olmo2_gen": (["olmo_2_generative::olmes"], {}),  # coqa squad jeopardy naturalqs drop
    "triviaqa": (["triviaqa::olmes"], {}),
    "bbh_cot": (["bbh:cot-v1::olmes"], {}),
    "arc_bpb": (["arc:rc:bpb::olmes:full"], {}),
    "mmlu_bpb": (["mmlu:rc:bpb::olmes"], {}),
    "basic_skills_bpb": (["basic_skills:rc:bpb::olmes"], {}),
    "math_bpb": (
        [
            f"minerva_math_{s}:bpb::olmes"
            for s in (
                "algebra",
                "counting_and_probability",
                "geometry",
                "intermediate_algebra",
                "number_theory",
                "prealgebra",
                "precalculus",
            )
        ],
        {},
    ),
    "humaneval_bpb": (["codex_humaneval:3shot:bpb::none"], {}),
    "mbpp_bpb": (["mbpp:3shot:bpb::none"], {}),
    # appendix / excluded from the column averages
    "mmlu_mc": (["mmlu:mc::olmes"], {}),
    "agi_eval1": (["agi_eval_english:1shot::olmes"], {}),
    "gsm8k5": (["gsm8k::olmes"], {"num_shots": 5}),
    "gsm8k8": (["gsm8k::olmes"], {}),
    "math500": (["minerva_math_500::olmes"], {}),
    "minerva_math": (["minerva_math::olmes"], {}),
    "humaneval3": (["codex_humaneval:3shot::olmo3"], {}),  # T 0.8 x 20, pass@1/10
    "mbpp3": (["mbpp:3shot::olmo3"], {}),
}
PAPER = [
    "core9",
    "mmlu_rc",
    "basic_skills",
    "olmo2_gen",
    "triviaqa",
    "bbh_cot",
    "arc_bpb",
    "mmlu_bpb",
    "basic_skills_bpb",
    "math_bpb",
    "humaneval_bpb",
    "mbpp_bpb",
]
GEN_TAGS = {
    "gsm8k5",
    "gsm8k8",
    "math500",
    "humaneval3",
    "mbpp3",
    "olmo2_gen",
    "minerva_math",
    "triviaqa",
    "bbh_cot",
}


def expand_groups(names):
    out = []
    for n in names:
        if n == "paper":
            out += PAPER
        elif n == "all":
            out += list(BENCH)
        elif n in BENCH:
            out.append(n)
        else:
            raise SystemExit(f"unknown group {n!r}; groups: paper, all, {', '.join(BENCH)}")
    return list(dict.fromkeys(out))
