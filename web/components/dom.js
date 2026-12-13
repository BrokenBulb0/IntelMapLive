const $ = selector => document.querySelector(selector);
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const icon = name => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
};
function button(label, className, action) {
  const node = make("button", className, label);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}
const utc = (value, options) => {
  if (!value || Number.isNaN(Date.parse(value))) return "";
  return new Intl.DateTimeFormat("en-GB", {...options, timeZone:"UTC"}).format(new Date(value));
};
function displayDate(value, full = false) {
  const dayOnly = /^\d{4}-\d{2}-\d{2}$/.test(value);
  const options = {day:full ? "numeric" : "2-digit", month:"short"};
  if (full) options.year = "numeric";
  if (!dayOnly) Object.assign(options, {hour:"2-digit", minute:"2-digit"});
  const formatted = utc(value, options);
  return formatted && full && !dayOnly ? formatted + " UTC" : formatted;
}
const fullDate = value => displayDate(value, true);

export { $, make, icon, button, utc, displayDate, fullDate };
