// The Essay Buddy icon. Only decoration: the name is always written next to it.
export default function Buddy({ size, fill = '#ffffff', outline = 'none' }) {
  return (
    <svg className="buddy" width={size} height={size * 0.94} viewBox="0 0 34 32" aria-hidden="true">
      <path
        d="M7 1h20a6 6 0 0 1 6 6v12a6 6 0 0 1-6 6H15l-8 6v-6a6 6 0 0 1-6-6V7a6 6 0 0 1 6-6z"
        fill={fill} stroke={outline}
      />
      <circle cx="12" cy="11" r="1.900" fill="#2b2118" />
      <circle cx="22" cy="11" r="1.900" fill="#2b2118" />
      <path
        d="M11.500 16.500c1.500 2.200 3.300 3.100 5.500 3.100s4-.9 5.500-3.100"
        fill="none" stroke="#d9560b" strokeWidth="2" strokeLinecap="round"
      />
    </svg>
  )
}
