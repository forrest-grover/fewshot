import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type CompareReport, type EvalReport, type Job, type TaskDetail } from "./api";
import Evaluate from "./Evaluate";
import { NO_EVAL, type EvalRun } from "./runs";
import { taskDetail } from "./test-data";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const withCalibration = (ece: number, eceCalibrated: number, helps: boolean, warnings: string[] = []) => ({
  accuracy: 0.9, macro_f1: 0.9, classes: ["a", "b"], confusion: [[9, 1], [1, 9]], method: "loo",
  calibration: { temperature: 2, ece, ece_calibrated: eceCalibrated, temperature_helps: helps, reliability: [], reliability_calibrated: [] },
  mistakes: [], predictions: [], n_examples: 20, n_scored: 20, per_class: {}, revision: 3,
  suggested_class_thresholds: {}, suggested_reject_below: null, top_k_accuracy: {}, warnings,
}) as unknown as EvalReport;

const show = (report: EvalReport) => render(<Evaluate task={taskDetail()} setTask={vi.fn()} run={(p) => p} models={null}
  state={{ ...NO_EVAL, uid: "uid-pets", report, rev: 3 }} setState={vi.fn()} compare={null} setCompare={vi.fn()} />);

describe("Evaluate after the task was made again elsewhere", () => {
  it("doesn't show the old task's report or comparison, even at the same revision", () => {
    const compared = { revision: 3, results: [{ embedder: "openclip:ViT-B-32@openai", accuracy: 0.9 }] } as unknown as CompareReport;
    const setState = vi.fn();
    render(<Evaluate task={taskDetail({ uid: "new" })} setTask={vi.fn()} run={(p) => p} models={null}
      state={{ ...NO_EVAL, uid: "old", report: withCalibration(0.2, 0.05, true), rev: 3 }} setState={setState}
      compare={{ uid: "old", report: compared, job: null }} setCompare={vi.fn()} />);
    expect(screen.queryByText(/Accuracy/)).toBeNull();
    expect(screen.queryByRole("table")).toBeNull(); // the comparison's
    expect(screen.getByRole("button", { name: "Run evaluation" })).toBeDefined();
  });

  it("starts the new task's evaluation afresh, for its uid", async () => {
    vi.spyOn(api, "startEvaluation").mockResolvedValue({ id: "j2" } as Job<EvalReport>);
    const setState = vi.fn();
    render(<Evaluate task={taskDetail({ uid: "new", examples: [{ id: "a" }, { id: "b" }] as TaskDetail["examples"] })} setTask={vi.fn()}
      run={(p) => p} models={null} state={{ ...NO_EVAL, uid: "old", report: withCalibration(0.2, 0.05, true), rev: 3 }}
      setState={setState} compare={null} setCompare={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Run evaluation" }));
    await waitFor(() => { expect(setState).toHaveBeenCalled(); });
    const f = setState.mock.calls[0][0] as (s: EvalRun | null) => EvalRun;
    expect(f({ ...NO_EVAL, uid: "old", report: withCalibration(0.2, 0.05, true), rev: 3 })).toEqual({ ...NO_EVAL, uid: "new", job: { id: "j2" } });
  });

  it("drops a start answered after the task was made again, rather than keep its job as the old task's", async () => {
    let answer: (j: Job<EvalReport>) => void = () => undefined;
    vi.spyOn(api, "startEvaluation").mockReturnValue(new Promise((res) => { answer = res; }));
    const setState = vi.fn();
    const examples = [{ id: "a" }, { id: "b" }] as TaskDetail["examples"];
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, models: null, state: null, setState, compare: null, setCompare: vi.fn() };
    const { rerender } = render(<Evaluate task={taskDetail({ uid: "old", examples })} {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Run evaluation" }));
    rerender(<Evaluate task={taskDetail({ uid: "new", examples })} {...props} />);
    answer({ id: "j1" } as Job<EvalReport>);
    await waitFor(() => { expect(screen.getByRole("button", { name: "Run evaluation" }).hasAttribute("disabled")).toBe(false); });
    expect(setState).not.toHaveBeenCalled();
  });
});

describe("Evaluate's calibration advice", () => {
  it("offers the temperature when the evaluation says it helps", () => {
    show(withCalibration(0.2, 0.05, true));
    expect(screen.getByText(/Temperature 2 brings it to/)).toBeDefined();
    expect(screen.getByRole("button", { name: "Apply temperature" })).toBeDefined();
  });

  it("offers nothing when the improvement is too small to matter, as the CLI does", () => {
    show(withCalibration(0.2, 0.198, false));
    expect(screen.getByText(/^Confidence calibration error [\d.]+%\.$/)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Apply temperature" })).toBeNull();
  });
});

describe("Evaluate's warnings", () => {
  it("shows what makes the numbers misleading, such as a task with one class", () => {
    show(withCalibration(0.2, 0.05, true, ["Only one class (a): every example is predicted as it"]));
    expect(screen.getByText(/Only one class \(a\)/)).toBeDefined();
  });
});
