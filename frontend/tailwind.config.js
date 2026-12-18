/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#FAFAF7",
        ink: "#000000",
        muted: "#55534E",
        line: "#DEDCD5",
        lapis: "#1F4FA3",
        marsh: "#2F7D4F",
        plum: "#7A3E8E",
        ochre: "#C47F17",
      },
      fontFamily: {
        sans: [
          '"IBM Plex Sans Arabic"',
          '"Noto Naskh Arabic"',
          '"Vazirmatn"',
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Tahoma",
          "sans-serif",
        ],
        kurdish: [
          '"Vazirmatn"',
          '"Noto Naskh Arabic"',
          '"IBM Plex Sans Arabic"',
          "system-ui",
          "sans-serif",
        ],
      },
    },
  },
  plugins: [],
};
