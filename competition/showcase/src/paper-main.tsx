import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./paper/paper.css";
import PaperApp from "./paper/PaperApp";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <PaperApp />
  </StrictMode>
);
