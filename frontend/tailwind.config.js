/** Scans templates and JS for class names. Run `npm run build` after changing classes. */
module.exports = {
  content: ["../templates/**/*.html", "../*/templates/**/*.html", "../static/js/**/*.js"],
  theme: {
    extend: {
      colors: {
        void: "#06040B",
        violet: { 400: "#A78BFA", 500: "#8B5CF6", 600: "#7C3AED" },
        lilac: "#C4B5FD",
        vein: "#22D3EE",
        ink: "#F3F0FF",
        haze: "#9A93B8",
      },
      fontFamily: {
        display: ['"Unbounded"', "system-ui", "sans-serif"],
        sans: ['"Instrument Sans"', "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
      },
      maxWidth: { page: "88rem" },
    },
  },
  plugins: [],
};
