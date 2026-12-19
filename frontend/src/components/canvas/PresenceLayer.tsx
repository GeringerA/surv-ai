"use client";

import React, { useMemo, useRef } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import { useShallow } from "zustand/react/shallow";

import { CollabParticipant, useCollabStore } from "@/stores/collabStore";

function ParticipantCursor({ participant }: { participant: CollabParticipant }) {
  const groupRef = useRef<THREE.Group | null>(null);
  const ringRef = useRef<THREE.Mesh | null>(null);
  const targetRef = useRef(new THREE.Vector3());

  useFrame(({ clock }) => {
    if (!groupRef.current || !participant.cursor_xyz) return;
    targetRef.current.set(...participant.cursor_xyz);
    groupRef.current.position.lerp(targetRef.current, 0.14);
    if (ringRef.current) {
      const pulse = 1.0 + Math.sin(clock.elapsedTime * 3.5) * 0.12;
      ringRef.current.scale.setScalar(pulse);
    }
  });

  if (!participant.cursor_xyz) return null;

  return (
    <group ref={groupRef} position={participant.cursor_xyz}>
      <mesh ref={ringRef} rotation={[0, 0, 0]} position={[0, 0, 0.08]} renderOrder={990}>
        <ringGeometry args={[0.38, 0.56, 32]} />
        <meshBasicMaterial color={participant.color} transparent opacity={0.9} side={THREE.DoubleSide} depthTest={false} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0.72]} renderOrder={991}>
        <coneGeometry args={[0.18, 0.9, 12]} />
        <meshBasicMaterial color={participant.color} transparent opacity={0.85} depthTest={false} />
      </mesh>
      <Html position={[0, 0, 1.55]} center zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold text-white shadow-lg backdrop-blur-md"
          style={{
            backgroundColor: "rgba(11, 14, 19, 0.88)",
            borderColor: participant.color,
          }}
        >
          <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: participant.color }} />
          <span>{participant.name}</span>
          {participant.is_agent && (
            <span className="rounded bg-[#EB5E28] px-1 py-px text-[8px] font-bold tracking-wider text-white">
              AI
            </span>
          )}
        </div>
      </Html>
    </group>
  );
}

export function PresenceLayer() {
  const { presenceVisible, participants, proposals, activeProposalId } = useCollabStore(
    useShallow((s) => ({
      presenceVisible: s.presenceVisible,
      participants: s.participants,
      proposals: s.proposals,
      activeProposalId: s.activeProposalId,
    }))
  );

  const activeProposal = useMemo(
    () => proposals.find((p) => p.id === activeProposalId && p.status === "pending") || null,
    [proposals, activeProposalId]
  );

  const proposalLinePts = useMemo(() => {
    if (!activeProposal) return null;
    const verts = activeProposal.proposed_geometry?.vertices;
    if (!verts || verts.length < 2) return null;
    const pts = verts.map((v): [number, number, number] => [v[0], v[1], v[2] + 0.08]);
    if (
      activeProposal.feature_type === "turn_arrow" ||
      activeProposal.feature_type === "crosswalk"
    ) {
      pts.push(pts[0]);
    }
    return pts;
  }, [activeProposal]);

  if (!presenceVisible) return null;

  return (
    <group>
      {participants.map((p) => (
        <ParticipantCursor key={p.session_id} participant={p} />
      ))}
      {proposalLinePts && activeProposal && (
        <group>
          <Line
            points={proposalLinePts}
            color="#a3e635"
            lineWidth={3}
            dashed
            dashSize={0.35}
            gapSize={0.18}
            depthTest={false}
          />
          <Html
            position={[proposalLinePts[0][0], proposalLinePts[0][1], proposalLinePts[0][2] + 0.7]}
            center
            zIndexRange={[18, 0]}
            style={{ pointerEvents: "none" }}
          >
            <div className="whitespace-nowrap rounded-sm border border-[#a3e635]/80 bg-[#0B0E13]/92 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#a3e635] shadow-lg">
              Gen-9: {activeProposal.label} ({Math.round(activeProposal.confidence * 100)}%)
            </div>
          </Html>
        </group>
      )}
    </group>
  );
}
