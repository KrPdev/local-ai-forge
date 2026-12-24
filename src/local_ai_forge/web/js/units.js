// Decimal units, like the sizes shown by download pages.
export function bytesOf(value, language) {
  const [size, unit] = value >= 1e9 ? [1e9, "G"] : value >= 1e6 ? [1e6, "M"] : [1e3, "k"];
  const digits = value >= 1e9 ? 2 : value >= 1e7 ? 0 : 1;
  return `${(value / size).toLocaleString(language, { minimumFractionDigits: digits, maximumFractionDigits: digits })} ${unit}${language === "fr" ? "o" : "B"}`;
}
