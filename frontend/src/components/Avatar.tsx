import { motion } from "framer-motion";
import { useEffect, useId, useState } from "react";
import type { Counsellor } from "../data/counsellors";

interface Props {
  counsellor: Counsellor;
  size?: number;
  /** 0..1 loudness of the voice, drives the mouth */
  level?: number;
  speaking?: boolean;
  rings?: boolean;
}

/** Illustrated counsellor portrait whose mouth moves with the voice and who blinks naturally. */
export function Avatar({ counsellor, size = 56, level = 0, speaking = false, rings = false }: Props) {
  const { look, tint, wash } = counsellor;
  const clip = useId();
  const [blink, setBlink] = useState(false);

  useEffect(() => {
    let t: ReturnType<typeof setTimeout>;
    const loop = () => {
      t = setTimeout(() => {
        setBlink(true);
        setTimeout(() => setBlink(false), 140);
        loop();
      }, 2500 + Math.random() * 3000);
    };
    loop();
    return () => clearTimeout(t);
  }, []);

  const open = speaking ? Math.min(1, 0.15 + level * 1.6) : 0;

  return (
    <div className="relative shrink-0" style={{ width: size, height: size }}>
      {rings && speaking && (
        <>
          {[0, 1].map((i) => (
            <motion.span
              key={i}
              className="absolute inset-0 rounded-full"
              style={{ border: `2px solid ${tint}` }}
              initial={{ scale: 1, opacity: 0.45 }}
              animate={{ scale: 1.25 + level * 0.25, opacity: 0 }}
              transition={{ duration: 1.6, repeat: Infinity, delay: i * 0.8, ease: "easeOut" }}
            />
          ))}
        </>
      )}
      <motion.svg
        viewBox="0 0 200 200"
        width={size}
        height={size}
        className="relative rounded-full"
        animate={speaking ? { y: [0, -1.5, 0] } : { y: 0 }}
        transition={speaking ? { duration: 0.9, repeat: Infinity } : {}}
        role="img"
        aria-label={`${counsellor.name}${speaking ? ", speaking" : ""}`}
      >
        <defs>
          <clipPath id={clip}>
            <circle cx="100" cy="100" r="100" />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clip})`}>
          <rect width="200" height="200" fill={wash} />
          <circle cx="100" cy="100" r="78" fill="#ffffff" opacity="0.7" />

          {look.hairStyle === "long" && (
            <path
              d="M58 92 C52 46 82 34 100 34 C122 34 150 46 142 92 L150 150 C138 160 126 158 120 150 L124 96 L76 96 L80 150 C72 158 60 160 50 150 Z"
              fill={look.hair}
            />
          )}

          {/* shoulders and neck */}
          <path d="M26 200 C28 152 64 136 100 136 C136 136 172 152 174 200 Z" fill={look.outfit} />
          <path d="M80 140 L100 162 L120 140 Z" fill="#ffffff" opacity="0.85" />
          <rect x="88" y="112" width="24" height="32" rx="10" fill={look.skin} />
          <rect x="88" y="112" width="24" height="14" rx="6" fill="#000" opacity="0.08" />

          {/* ears and head */}
          <circle cx="64" cy="92" r="8" fill={look.skin} />
          <circle cx="136" cy="92" r="8" fill={look.skin} />
          <ellipse cx="100" cy="88" rx="36" ry="42" fill={look.skin} />

          {look.beard && (
            <path
              d="M66 92 C68 126 84 132 100 132 C116 132 132 126 134 92 C128 110 120 116 100 116 C80 116 72 110 66 92 Z"
              fill={look.hair}
              opacity="0.92"
            />
          )}

          {/* hair */}
          {look.hairStyle === "bun" && (
            <>
              <circle cx="100" cy="40" r="15" fill={look.hair} />
              <path d="M62 88 C58 54 80 44 100 44 C120 44 142 54 138 88 C132 66 116 60 100 62 C84 60 68 66 62 88 Z" fill={look.hair} />
            </>
          )}
          {look.hairStyle === "short" && (
            <path d="M63 84 C58 52 80 42 102 42 C124 42 142 54 137 84 C134 70 124 60 100 61 C82 60 68 68 63 84 Z" fill={look.hair} />
          )}
          {look.hairStyle === "long" && (
            <path d="M62 90 C58 54 80 42 100 42 C122 42 142 54 138 90 C130 64 112 58 96 60 C82 62 70 72 62 90 Z" fill={look.hair} />
          )}
          {look.hairStyle === "curly" &&
            [
              [70, 66], [80, 54], [94, 48], [108, 48], [122, 54], [131, 66], [64, 80], [136, 80], [87, 58], [115, 58], [100, 56],
            ].map(([cx, cy], i) => <circle key={i} cx={cx} cy={cy} r="11" fill={look.hair} />)}

          {/* brows */}
          <path d="M78 76 Q86 71 94 75" stroke={look.hair} strokeWidth="3" fill="none" strokeLinecap="round" />
          <path d="M106 75 Q114 71 122 76" stroke={look.hair} strokeWidth="3" fill="none" strokeLinecap="round" />

          {/* eyes */}
          <g style={{ transformOrigin: "100px 88px", transform: `scaleY(${blink ? 0.1 : 1})`, transition: "transform 80ms" }}>
            <ellipse cx="86" cy="88" rx="4" ry="5" fill="#2a2230" />
            <ellipse cx="114" cy="88" rx="4" ry="5" fill="#2a2230" />
            <circle cx="87.5" cy="86" r="1.3" fill="#fff" />
            <circle cx="115.5" cy="86" r="1.3" fill="#fff" />
          </g>
          {look.glasses && (
            <g stroke="#3b3550" strokeWidth="2.2" fill="none">
              <circle cx="86" cy="88" r="11" />
              <circle cx="114" cy="88" r="11" />
              <path d="M97 88 Q100 85 103 88" />
            </g>
          )}

          {/* nose and cheeks */}
          <path d="M100 92 Q97 101 101 103" stroke="#000" strokeOpacity="0.18" strokeWidth="2.5" fill="none" strokeLinecap="round" />
          <circle cx="78" cy="103" r="6" fill="#ff8a8a" opacity="0.18" />
          <circle cx="122" cy="103" r="6" fill="#ff8a8a" opacity="0.18" />

          {/* mouth */}
          {speaking ? (
            <motion.ellipse
              cx="100"
              cy="113"
              rx={7 + open * 2}
              animate={{ ry: 1.5 + open * 7 }}
              transition={{ duration: 0.08 }}
              fill="#7a3340"
            />
          ) : (
            <path d="M90 111 Q100 119 110 111" stroke="#7a3340" strokeWidth="3" fill="none" strokeLinecap="round" />
          )}
        </g>
      </motion.svg>
    </div>
  );
}
