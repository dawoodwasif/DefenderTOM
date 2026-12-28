from dtom.runner import build_jobs, done_keys, execute, job_key


def test_resume_skips_finished_and_survives_a_cut_line(tmp_path):
    jobs = [dict(exp="t", env="alloc", attacker="L1", method="heuristic", model="none", budget=1, noise=[0, 0], response="full", seed=s) for s in range(5000, 5006)]
    log = []
    execute(jobs[:3], tmp_path, 1, log=log.append)
    f = next(tmp_path.glob("*.jsonl"))
    f.write_text(f.read_text()[:-40])                     # simulate a crash in the middle of a line
    assert len(done_keys(tmp_path)) == 2
    f.write_text(f.read_text() + "\n")
    execute(jobs, tmp_path, 2, log=log.append)
    assert done_keys(tmp_path) == {job_key(j) for j in jobs}
    assert "2 already done, 4 to run" in log[-2]


def test_grid_is_paired_and_free_of_tuning_seeds():
    non, llm = build_jobs("nonllm"), build_jobs("llm")
    assert len({job_key(j) for j in non + llm}) == len(non) + len(llm)
    for j in non + llm:
        assert j["seed"] < 1000 if j["env"] == "cage" else j["seed"] >= 10000
    have = {(j["env"], j["attacker"], j["budget"], str(j["noise"]), j["seed"]) for j in non if j["method"] == "heuristic"}
    for j in llm:
        assert (j["env"], j["attacker"], j["budget"], str(j["noise"]), j["seed"]) in have
