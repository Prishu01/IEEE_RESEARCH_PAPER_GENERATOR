export default function BrandLogo({ size = 38 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      style={{
        flexShrink: 0,
        borderRadius: 11,
        boxShadow: '0 4px 12px rgba(0, 0, 0, 0.2)',
      }}
    >
      <rect width="64" height="64" rx="16" fill="#26254d" />
      <rect
        x="1.5"
        y="1.5"
        width="61"
        height="61"
        rx="14.5"
        stroke="#FA9B2E"
        strokeOpacity="0.45"
        strokeWidth="1.5"
      />
      <rect x="15" y="12" width="32" height="40" rx="5" fill="#FAF7F0" />
      <rect x="21" y="18" width="20" height="3.5" rx="1.75" fill="#FA9B2E" />
      <rect x="20" y="25.5" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="20" y="31" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="20" y="36.5" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="20" y="42" width="7" height="2.6" rx="1.3" fill="#353466" />
      <rect x="32.5" y="25.5" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="32.5" y="31" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="32.5" y="36.5" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <rect x="32.5" y="42" width="9.5" height="2.6" rx="1.3" fill="#353466" />
      <path
        d="M47 7L49.2 13.8L56 16L49.2 18.2L47 25L44.8 18.2L38 16L44.8 13.8L47 7Z"
        fill="#FA9B2E"
        stroke="#26254d"
        strokeWidth="2"
        strokeLinejoin="round"
      />
    </svg>
  );
}
