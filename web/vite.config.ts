import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Fixed ports for this project (ENGINEERING.md section 3): API 8006, dashboard dev server 5106.
const api = { "/api": { target: "http://127.0.0.1:8006" } };

export default defineConfig({
  plugins: [react()],
  server: { port: 5106, strictPort: true, proxy: api },
  preview: { port: 5106, strictPort: true, proxy: api },
});
