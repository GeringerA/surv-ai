import React from "react";

export function SurvLogoMark({
  className = "h-7 w-auto",
  strokeWidth = 9.5,
}: {
  className?: string;
  strokeWidth?: number;
}) {
  return (
    <svg
      viewBox="0 0 100 194"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M 50 10 L 22 38 L 22 83 L 50 111 L 50 150"
        stroke="currentColor"
        strokeWidth={strokeWidth}
        strokeLinejoin="miter"
        strokeLinecap="butt"
      />
      <path
        d="M 50 10 L 78 38 L 78 83 L 64 97"
        stroke="currentColor"
        strokeWidth={strokeWidth}
        strokeLinejoin="miter"
        strokeLinecap="butt"
      />
      <path
        d="M 50 44 L 50 83 L 78 111 L 78 156 L 50 184"
        stroke="currentColor"
        strokeWidth={strokeWidth}
        strokeLinejoin="miter"
        strokeLinecap="butt"
      />
      <path
        d="M 36 97 L 22 111 L 22 156 L 50 184"
        stroke="currentColor"
        strokeWidth={strokeWidth}
        strokeLinejoin="miter"
        strokeLinecap="butt"
      />
    </svg>
  );
}

export function TopoContourBackdrop() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 1440 900"
      preserveAspectRatio="xMidYMid slice"
      className="pointer-events-none fixed inset-0 z-0 h-full w-full opacity-90"
    >
      <g fill="none" stroke="rgba(155, 145, 130, 0.22)" strokeWidth="1.2">
        <path d="M-80 210 C 140 165, 290 60, 470 -30" />
        <path d="M-90 285 C 175 230, 345 95, 560 -30" />
        <path d="M-100 365 C 215 295, 415 130, 660 -30" />
        <path d="M-110 450 C 260 365, 490 165, 765 -30" />

        <path d="M 960 -30 C 1020 140, 1180 230, 1490 250" />
        <path d="M 860 -30 C 950 185, 1140 295, 1500 325" />
        <path d="M 760 -30 C 875 230, 1095 365, 1510 405" />

        <path d="M -90 790 C 190 735, 360 605, 620 650 C 870 695, 1110 565, 1510 610" />
        <path d="M -90 865 C 225 805, 405 680, 665 725 C 915 768, 1150 640, 1510 690" />
        <path d="M 380 940 C 570 810, 770 835, 990 770 C 1185 712, 1340 735, 1510 780" />
      </g>
    </svg>
  );
}
