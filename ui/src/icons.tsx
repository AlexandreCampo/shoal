import { FlaskConical, Folder, Sigma, SlidersHorizontal, Target } from "lucide-preact";

/** Drawn for Shoal: each shows the thing itself, on the 24 × 24 grid of the other icons. */
const Draw = ({ size, children }: { size: number; children: any }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden>{children}</svg>
);
/** Two states that hand over to each other. */
const States = ({ size }: { size: number }) => (
  <Draw size={size}>
    <circle cx="6" cy="6.5" r="4" />
    <circle cx="18" cy="17.5" r="4" />
    <path d="M13 5c4 0 6 2 6 5.6M16.4 8.2l2.6 2.6 2.4-2.8" />
    <path d="M11 19c-4 0-6-2-6-5.6M7.6 15.8L5 13.2 2.6 16" />
  </Draw>
);
/** Three layers of neurons. */
const Neurons = ({ size }: { size: number }) => (
  <Draw size={size}>
    <g stroke-width="1.3"><path d="M4 7l8-3.5M4 7l8 5M4 7l8 13.5M4 17L12 3.5M4 17l8-5M4 17l8 3.5M12 3.5l8 8.5M12 12h8M12 20.5l8-8.5" /></g>
    <g fill="currentColor" stroke="none"><circle cx="4" cy="7" r="2.7" /><circle cx="4" cy="17" r="2.7" /><circle cx="12" cy="3.5" r="2.7" /><circle cx="12" cy="12" r="2.7" /><circle cx="12" cy="20.5" r="2.7" /><circle cx="20.5" cy="12" r="2.9" /></g>
  </Draw>
);
/** An arena from above: a robot, and where it should go. */
const ArenaIcon = ({ size }: { size: number }) => (
  <Draw size={size}>
    <circle cx="12" cy="12" r="10" />
    <circle cx="15.5" cy="8" r="2.6" fill="currentColor" stroke="none" />
    <path d="M12.6 11.6L5.4 13.4l3.2 2 1.9 3.3z" fill="currentColor" stroke-width="1.2" />
  </Draw>
);
/** Two controllers joined by a wire. */
const Wired = ({ size }: { size: number }) => (
  <Draw size={size}>
    <rect x="1.5" y="3" width="8.5" height="8.5" rx="1.5" />
    <rect x="14" y="12.5" width="8.5" height="8.5" rx="1.5" />
    <path d="M10 7.25h6.25a2 2 0 0 1 2 2v3.25" />
  </Draw>
);
/** Generations: from one, several; the filled ones are kept. */
const Lineage = ({ size }: { size: number }) => (
  <Draw size={size}>
    <path d="M6 12c4 0 2.5-6.5 6-6.5M6 12c4 0 2.5 6.5 6 6.5M12 5.5h6.5M12 5.5c3 0 3 5 6.5 5" />
    <g fill="currentColor"><circle cx="4" cy="12" r="1.9" /><circle cx="12" cy="5.5" r="1.5" /><circle cx="20" cy="5.5" r="1.9" /></g>
    <circle cx="13.5" cy="18.5" r="2" fill="var(--sheet, #fff)" /><circle cx="20" cy="11.2" r="1.9" fill="var(--sheet, #fff)" />
  </Draw>
);

export const Icon = ({ kind, size = 15 }: { kind: string; size?: number }) => {
  const I: any = { program: States, network: Neurons, assembly: Wired, task: ArenaIcon, configuration: SlidersHorizontal, experiment: FlaskConical, evolution: Lineage, model: Sigma, fitness: Target }[kind] || Folder;
  return <I size={size} />;
};
