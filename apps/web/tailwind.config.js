/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#0D0D0F",
        surface: "#141418",
        surfaceHover: "#1B1B21",
        border: "#222228",
        muted: "#8A8A96",
      },
    },
  },
  plugins: [],
};
