import { describe, expect, it } from "vitest";
import { clock, pct, prob, sim, thr } from "./format";

describe("format", () => {
  it("shows a time in a clip as minutes, seconds and tenths", () => {
    expect([clock(0), clock(9.96), clock(61.04), clock(600)]).toEqual(["0:00.0", "0:10.0", "1:01.0", "10:00.0"]);
  });

  it("shows a relative score with two significant digits, never as 100%", () => {
    expect([prob(0.9999), prob(0.995), prob(0.5), prob(0.0532), prob(0.004), prob(0), prob(null), prob(Number.NaN)])
      .toEqual([">99%", ">99%", "50%", "5.3%", "<1%", "0%", "–", "–"]);
  });

  it("shows rates, similarities and thresholds with their own precision", () => {
    expect([pct(0.975), pct(undefined), sim(0.7149), sim(null), thr(0.82)]).toEqual(["97.5%", "–", "0.71", "–", "0.820"]);
  });
});
