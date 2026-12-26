import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone", // emit a self-contained server for a small Docker image
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
