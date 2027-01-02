import json
from dataclasses import replace

import numpy as np
import pytest
from test_metrics import count_rows, digits, make_run

from experiments import concurrency as cc
from experiments import study3 as s3
from experiments.metrics import make_data
from experiments.mnist_classifier import train_classifier
from experiments.pilot import _train_config
from experiments.small import SMALL, to_classifier_input
from experiments.study3 import ARMS, NOT_APPLICABLE, SEEDS, bits_vs_oracle, decide, oracle, plan, run_job, score
from scratchdiff.data import round_to_levels
from scratchdiff.nn import DiTConfig
from scratchdiff.predict import model_fn_from
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule
from scratchdiff.train import load_run, schedule_for

TINY = DiTConfig(image_size=14, patch=2, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=10)
TIE = "the three arms tie on class accuracy at this setting"


def grid_digits(per_class, seed):
    x, y = digits(per_class, seed)
    return round_to_levels(x), y


@pytest.fixture(scope="module")
def world():
    x_tr, y_tr = grid_digits(8, seed=3)
    x_te, y_te = grid_digits(10, seed=2)
    net = train_classifier(to_classifier_input(grid_digits(30, seed=1)[0]), grid_digits(30, seed=1)[1], epochs=2)
    return (x_tr, y_tr), (x_te, y_te), net, make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)


@pytest.fixture(scope="module")
def trained(world, tmp_path_factory):
    """Nine tiny finished runs, the same nine jobs the study plans."""
    jobs = plan(tmp_path_factory.mktemp("s3"), steps=4, model=TINY)
    for job in jobs:
        run_job(job, world[0])
    return {j.name: j for j in jobs}


def job_of(root, arm="linear-eps", seed=0, **over):
    job = next(j for j in plan(root, steps=4, model=TINY) if j.arm == arm and j.seed == seed)
    return replace(job, cfg=replace(job.cfg, **over))


def result_of(acc, excess=None):
    """Scores for `decide`: accuracy per arm and seed, and the excess bits of the epsilon arms."""
    excess = {"linear-eps": [0.02] * 3, "cosine-eps": [0.02] * 3} if excess is None else excess
    return {arm: [{"seed": i, "class_accuracy": a, "bits": {"excess": excess[arm][i]} if arm in excess else NOT_APPLICABLE}
                  for i, a in enumerate(v)] for arm, v in acc.items()}


def pair(d, a, b):
    return next(p for p in d["pairs"] if {p["a"], p["b"]} == {a, b})


# ---- plan and training ----

def test_plan_lists_nine_jobs_with_the_chosen_rate(tmp_path):
    jobs = plan(tmp_path)
    assert [j.name for j in jobs] == [f"{a}-s{s}" for a in ARMS for s in SEEDS] and len(jobs) == 9
    assert {(j.cfg.objective, j.cfg.schedule) for j in jobs} == set(ARMS.values())
    assert all(j.cfg.lr == 4e-3 and j.cfg.ema_decays == (0.999,) and j.cfg.steps == 6000 and j.cfg.model == SMALL for j in jobs)
    assert all(j.run_dir == tmp_path / j.name and j.cfg.seed == j.seed for j in jobs)
    pilot_cfg = _train_config(4e-3, 6000, (0.999,), SMALL, 64)  # what the 4.6 winner was trained with
    assert jobs[0].cfg == pilot_cfg


def test_run_job_skips_a_finished_run(world, tmp_path, monkeypatch):
    job = job_of(tmp_path)
    assert run_job(job, world[0]) is True
    monkeypatch.setattr(s3, "train", lambda *a, **k: pytest.fail("a finished run must not be trained again"))
    assert run_job(job, world[0]) is False


def test_run_job_refuses_a_changed_config(world, tmp_path):
    job = job_of(tmp_path)
    run_job(job, world[0])
    with pytest.raises(ValueError, match="different config"):
        run_job(replace(job, cfg=replace(job.cfg, lr=1e-3)), world[0])


def test_run_job_finishes_a_run_that_stopped_part_way(world, tmp_path):
    job = job_of(tmp_path, ckpt_every=2)
    make_run(job.run_dir, job.cfg, kill_at=2, x=world[0][0], y=world[0][1])
    with pytest.raises(ValueError, match="stopped at step"):
        load_run(job.run_dir, require_complete=True)
    assert run_job(job, world[0]) is True
    assert load_run(job.run_dir, require_complete=True).config == job.cfg


# ---- scoring ----

@pytest.mark.parametrize("arm", list(ARMS))
def test_score_uses_fifty_network_calls_for_every_arm(arm, world, trained, monkeypatch):
    rows = count_rows(monkeypatch)
    r = score(trained[f"{arm}-s0"], world[3], world[2], n=10)
    assert sum(rows) == 10 * 50 and r["steps"] == 50 and r["guidance"] == 1.0
    assert r["sampler"] == ("euler" if arm == "flow" else "ddim") and r["arm"] == arm and r["seed"] == 0


def test_score_records_the_machine_that_made_it(world, trained):
    env = score(trained["linear-eps-s0"], world[3], world[2], n=10)["env"]
    assert {"python", "numpy", "torch", "platform", "cpu_count"} <= set(env) and env["cpu_count"] >= 1


def test_flow_arm_reports_bits_per_dimension_as_not_applicable(world, trained):
    assert score(trained["flow-s0"], world[3], world[2], n=10)["bits"] == NOT_APPLICABLE
    for arm in ("linear-eps", "cosine-eps"):
        bits = score(trained[f"{arm}-s0"], world[3], world[2], n=10)["bits"]
        assert set(bits) == {"model", "oracle", "excess"} and np.isfinite(list(bits.values())).all()
        assert bits["excess"] == pytest.approx(bits["model"] - bits["oracle"])


def test_bits_are_scored_with_the_ema_weights_that_made_the_samples(world, trained):
    job = trained["linear-eps-s0"]
    run, ref, s = load_run(job.run_dir, require_complete=True), world[3], schedule_for(job.cfg)
    raw = bits_vs_oracle(model_fn_from(run.model), s, ref.ref14, ref.y_ref)
    with run.emas[0.999].applied(run.model):
        smoothed = bits_vs_oracle(model_fn_from(run.model), s, ref.ref14, ref.y_ref)
    assert raw["model"] != pytest.approx(smoothed["model"])  # the two weight sets must be told apart for this test to mean anything
    assert score(job, ref, world[2], n=10)["bits"] == pytest.approx(smoothed)


def test_score_refuses_a_run_that_stopped_part_way(world, tmp_path):
    job = job_of(tmp_path, ckpt_every=2)
    make_run(job.run_dir, job.cfg, kill_at=2, x=world[0][0], y=world[0][1])
    with pytest.raises(ValueError, match="stopped at step"):
        score(job, world[3], world[2], n=10)


def test_score_refuses_a_run_made_with_another_config(world, trained):
    job = trained["linear-eps-s0"]
    with pytest.raises(ValueError, match="different config"):
        score(replace(job, cfg=replace(job.cfg, lr=1e-3)), world[3], world[2], n=10)


def test_score_leaves_the_trained_weights_unchanged(world, trained):
    job = trained["linear-eps-s0"]
    before = {f: (job.run_dir / f).read_bytes() for f in ("ckpt.npz", "config.json")}
    score(job, world[3], world[2], n=10)
    assert {f: (job.run_dir / f).read_bytes() for f in before} == before


BOTH = pytest.mark.parametrize("betas", [linear_betas, cosine_betas], ids=["linear", "cosine"])


@BOTH
def test_oracle_excess_is_zero_for_the_oracle_and_positive_for_a_biased_model(betas):
    s = make_schedule(betas())
    x0, y = grid_digits(3, seed=5)
    assert bits_vs_oracle(oracle(s, x0), s, x0, y)["excess"] == pytest.approx(0.0, abs=1e-9)
    biased = bits_vs_oracle(lambda x_t, t, y: oracle(s, x0)(x_t, t, y) + 0.5, s, x0, y)
    assert biased["excess"] > 0.01 and biased["model"] > biased["oracle"]


def test_oracle_bits_follow_the_schedule_they_are_scored_under():
    x0, y = grid_digits(3, seed=5)
    a, b = (bits_vs_oracle(oracle(s, x0), s, x0, y)["oracle"] for s in (make_schedule(linear_betas()), make_schedule(cosine_betas())))
    assert a != pytest.approx(b)


# ---- the decision ----

def test_decide_calls_a_gap_inside_the_seed_range_a_tie():
    d = decide(result_of({"linear-eps": [0.86, 0.87, 0.88], "cosine-eps": [0.86, 0.89, 0.92], "flow": [0.50, 0.51, 0.52]}))
    p = pair(d, "linear-eps", "cosine-eps")
    assert p["different"] is False and p["higher"] is None
    assert p["gap"] == pytest.approx(0.02) and p["threshold"] == pytest.approx(0.06)


def test_decide_calls_a_gap_outside_the_seed_range_a_difference():
    d = decide(result_of({"linear-eps": [0.86, 0.87, 0.88], "cosine-eps": [0.94, 0.95, 0.96], "flow": [0.50, 0.51, 0.52]}))
    p = pair(d, "linear-eps", "cosine-eps")
    assert p["different"] is True and p["higher"] == "cosine-eps"
    assert d["order"] == ["cosine-eps", "linear-eps", "flow"]


@pytest.mark.parametrize(("other", "different"), [(0.91, False), (0.92, True)])
def test_decide_uses_the_sampling_floor_when_seed_ranges_are_tiny(other, different):
    d = decide(result_of({"linear-eps": [0.90] * 3, "cosine-eps": [other] * 3, "flow": [0.50] * 3}))
    p = pair(d, "linear-eps", "cosine-eps")
    assert p["different"] is different  # seeds agree to the digit, yet 3000 samples cannot split 0.01
    assert p["threshold"] == pytest.approx(2 * np.sqrt(0.9 * 0.1 / 3000 + other * (1 - other) / 3000))


def test_decide_calls_a_gap_equal_to_the_threshold_a_tie():
    d = decide(result_of({"linear-eps": [0.25, 0.50, 0.75], "cosine-eps": [1.0] * 3, "flow": [0.5] * 3}))
    p = pair(d, "linear-eps", "cosine-eps")
    assert p["gap"] == p["threshold"] == 0.5 and p["different"] is False  # registered as strictly greater


def test_decide_takes_the_sampling_floor_from_the_sample_count_of_the_scores():
    scores = result_of({"linear-eps": [0.90] * 3, "cosine-eps": [0.92] * 3, "flow": [0.50] * 3})
    assert pair(decide(scores), "linear-eps", "cosine-eps")["different"] is True  # 3000 samples split 0.02
    for rows in scores.values():
        for r in rows:
            r["n"] = 300
    p = pair(decide(scores), "linear-eps", "cosine-eps")
    assert p["different"] is False and p["threshold"] == pytest.approx(2 * np.sqrt(0.9 * 0.1 / 300 + 0.92 * 0.08 / 300))
    scores["flow"][0]["n"] = 3000
    with pytest.raises(ValueError, match="sample counts"):
        decide(scores)


def test_decide_says_the_three_arms_tie_in_the_words_registered_in_advance():
    d = decide(result_of({"linear-eps": [0.85, 0.88, 0.91], "cosine-eps": [0.86, 0.89, 0.92], "flow": [0.84, 0.87, 0.90]}))
    assert d["verdict"] == TIE and not any(p["different"] for p in d["pairs"])


def test_decide_does_not_say_tie_when_any_pair_differs():
    d = decide(result_of({"linear-eps": [0.90] * 3, "cosine-eps": [0.90] * 3, "flow": [0.60] * 3}))
    assert d["verdict"] != TIE and [p["different"] for p in d["pairs"]].count(True) == 2


def test_decide_judges_bits_by_the_seed_range_of_the_excess():
    acc = {"linear-eps": [0.9] * 3, "cosine-eps": [0.9] * 3, "flow": [0.9] * 3}
    far = decide(result_of(acc, {"linear-eps": [0.020, 0.021, 0.022], "cosine-eps": [0.030, 0.031, 0.032]}))["bits"]
    assert far["pair"]["different"] is True and far["pair"]["lower"] == "linear-eps" and far["flow"] == NOT_APPLICABLE
    assert far["linear-eps"]["mean_excess"] == pytest.approx(0.021) and far["linear-eps"]["range"] == pytest.approx(0.002)
    wide = decide(result_of(acc, {"linear-eps": [0.00, 0.02, 0.04], "cosine-eps": [0.01, 0.03, 0.05]}))["bits"]
    assert wide["pair"]["different"] is False and wide["pair"]["lower"] is None


def test_decide_refuses_a_missing_arm_or_a_seed_count_that_differs():
    ok = {"linear-eps": [0.9] * 3, "cosine-eps": [0.9] * 3, "flow": [0.9] * 3}
    with pytest.raises(ValueError, match="flow"):
        decide(result_of({k: v for k, v in ok.items() if k != "flow"}))
    with pytest.raises(ValueError, match="seeds"):
        decide(result_of({**ok, "flow": [0.9] * 2}))


# ---- the command line ----

def test_train_command_trains_every_job_and_a_rerun_trains_none(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 8000.0)
    argv = ["train", "--root", str(tmp_path), "--steps", "2", "--wait-minutes", "0"]
    assert s3.main(argv, data=(*world[0], *world[1]), model=TINY) == 0
    assert capsys.readouterr().out.count("trained ") == 9
    assert all(load_run(j.run_dir, require_complete=True) for j in plan(tmp_path, steps=2, model=TINY))
    assert s3.main(argv, data=(*world[0], *world[1]), model=TINY) == 0
    out = capsys.readouterr().out
    assert out.count("trained ") == 0 and out.count("already done") == 9


def test_train_command_stops_with_a_message_when_no_job_fits_in_memory(world, tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 300.0)
    with pytest.raises(RuntimeError, match="not enough free memory"):
        s3.main(["train", "--root", str(tmp_path), "--steps", "2", "--wait-minutes", "0"], data=(*world[0], *world[1]), model=TINY)


def test_seeds_flag_trains_and_scores_only_the_named_seeds(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 8000.0)
    kw = dict(data=(*world[0], *world[1]), net=world[2], model=TINY)
    common = ["--root", str(tmp_path), "--steps", "2"]
    assert s3.main(["train", *common, "--wait-minutes", "0", "--seeds", "2"], **kw) == 0
    out = capsys.readouterr().out
    assert out.count("trained ") == 3 and "-s0" not in out and "-s1" not in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cosine-eps-s2", "flow-s2", "linear-eps-s2"]  # every arm, one seed
    assert s3.main(["score", *common, "--n", "10", "--ref-per-class", "5", "--seeds", "2"], **kw) == 0
    assert capsys.readouterr().out.count("scored ") == 3
    assert len(list(tmp_path.glob("*/score.json"))) == 3


def test_seeds_flag_rejects_an_unknown_seed_and_report_needs_all_nine(tmp_path):
    with pytest.raises(SystemExit):
        s3.main(["train", "--root", str(tmp_path), "--seeds", "7"])
    with pytest.raises(SystemExit):  # the decision compares every seed of every arm, so report takes no subset
        s3.main(["report", "--root", str(tmp_path), "--seeds", "2"])


def test_report_refuses_a_score_filed_under_another_run(tmp_path):
    for job in plan(tmp_path, steps=4, model=TINY):
        job.run_dir.mkdir()
        bits = NOT_APPLICABLE if job.arm == "flow" else {"model": 1.0, "oracle": 0.9, "excess": 0.1}
        row = {"arm": job.arm, "seed": job.seed, "class_accuracy": 0.9, "n": 10, "bits": bits, "env": {"cpu_count": 4}}
        (job.run_dir / "score.json").write_text(json.dumps(row), encoding="utf-8")
    report = ["report", "--root", str(tmp_path), "--steps", "4", "--out", str(tmp_path / "study3.json")]
    assert s3.main(report) == 0
    for one, other in [("linear-eps-s0", "linear-eps-s1"), ("linear-eps-s0", "cosine-eps-s0")]:  # another seed, then another arm
        a, b = tmp_path / one / "score.json", tmp_path / other / "score.json"
        a_text, b_text = a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")
        a.write_text(b_text, encoding="utf-8")
        b.write_text(a_text, encoding="utf-8")  # as if two downloaded folders were merged the wrong way
        with pytest.raises(ValueError, match=f"{other}.*not {one}"):
            s3.main([*report, "--force"])
        a.write_text(a_text, encoding="utf-8")
        b.write_text(b_text, encoding="utf-8")


def test_score_then_report_write_the_decision(world, trained, tmp_path, monkeypatch, capsys):
    root, out = next(iter(trained.values())).run_dir.parent, tmp_path / "study3.json"
    kw = dict(data=(*world[0], *world[1]), net=world[2], model=TINY)
    with pytest.raises(FileNotFoundError, match="not scored"):
        s3.main(["report", "--root", str(root), "--steps", "4", "--out", str(out)], **kw)
    assert s3.main(["score", "--root", str(root), "--steps", "4", "--n", "10", "--ref-per-class", "5"], **kw) == 0
    assert capsys.readouterr().out.count("scored ") == 9
    assert s3.main(["score", "--root", str(root), "--steps", "4", "--n", "10", "--ref-per-class", "5"], **kw) == 0
    assert capsys.readouterr().out.count("scored ") == 0  # a rerun reuses every score.json
    assert s3.main(["score", "--root", str(root), "--steps", "4", "--n", "20", "--ref-per-class", "5"], **kw) == 0
    assert capsys.readouterr().out.count("scored ") == 9  # but a score made with another sample count is not reused
    assert s3.main(["report", "--root", str(root), "--steps", "4", "--out", str(out)], **kw) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result["scores"]) == set(ARMS) and all(len(v) == 3 for v in result["scores"].values())
    assert result["decision"] == decide(result["scores"])
    assert result["env"] == [result["scores"]["flow"][0]["env"]]  # one machine scored all nine, so one entry
    report = ["report", "--root", str(root), "--steps", "4", "--out", str(out)]
    with pytest.raises(FileExistsError, match="--force"):
        s3.main(report, **kw)
    assert s3.main([*report, "--force"], **kw) == 0
