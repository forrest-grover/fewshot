type Cell = string | number | boolean | null;

/** A plain number, such as "-0.1235" or "1e-5", which a spreadsheet reads as that number. */
const PLAIN_NUMBER = /^-?\d+(\.\d+)?(e[-+]?\d+)?$/i;

/** One CSV cell. A text cell that a spreadsheet would read as a formula (starting with = + - @,
 * tab or carriage return, as a file name or class name might) gets a leading ' so it stays text;
 * a plain negative number doesn't, so it stays a number. A cell with a ; is quoted too (as are
 * those with a comma, quote or line break): a spreadsheet set to use ; as the separator (as in
 * much of Europe) would otherwise split it, and the part after the ; might start a formula. */
export function csvCell(v: Cell): string {
  let s = v === null ? "" : String(v);
  if (typeof v === "string" && /^[=+\-@\t\r]/.test(s) && !PLAIN_NUMBER.test(s)) s = `'${s}`;
  return /[",;\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** ``rows`` (the first is the header) as CSV text. */
export function csvText(rows: Cell[][]): string {
  return rows.map((r) => r.map(csvCell).join(",")).join("\n") + "\n";
}

/** Download ``rows`` (the first is the header) as a CSV file named ``name``. */
export function downloadCsv(name: string, rows: Cell[][]) {
  // With a byte order mark, by which Excel knows it is UTF-8 (else non-ASCII names come out garbled).
  const blob = new Blob(["\uFEFF", csvText(rows)], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => { URL.revokeObjectURL(url); }, 0);
}
