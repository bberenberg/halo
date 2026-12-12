export const tasksPerPass = 720;

export type Grading = "original" | "audited";

export const matchedResults = [
  {
    track: "ft-mistral",
    original: { stock: [297, 291, 293], final: [704, 705, 702] },
    audited: { stock: [293, 287, 289], final: [700, 700, 697] },
  },
  {
    track: "ft-hf",
    original: { stock: [366, 367, 362], final: [695, 694, 694] },
    audited: { stock: [362, 362, 357], final: [669, 669, 669] },
  },
  {
    track: "ft-nemotron",
    original: { stock: [306, 300, 297], final: [672, 671, 670] },
    audited: { stock: [296, 291, 287], final: [654, 655, 653] },
  },
  {
    track: "ft-gemma",
    original: { stock: [399, 395, 402], final: [661, 662, 663] },
    audited: { stock: [386, 382, 389], final: [657, 661, 659] },
  },
] as const;

export function meanSuccess(passes: readonly number[]) {
  return (100 * passes.reduce((sum, count) => sum + count, 0)) / (tasksPerPass * passes.length);
}
