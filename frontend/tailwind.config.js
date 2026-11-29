/** Scans templates and JS for class names. Run `npm run build` after changing classes. */
module.exports = {
  content: ["../templates/**/*.html", "../*/templates/**/*.html", "../static/js/**/*.js"],
  theme: { extend: {} },
  plugins: [],
};
