export default function Home() {
  return (
    <main className="mx-auto flex min-h-svh max-w-[1120px] flex-col justify-center px-6 py-24">
      <h1 className="text-[48px] leading-none font-normal tracking-heading sm:text-[60px]">
        Proviso
      </h1>
      <p className="mt-8 max-w-[34ch] text-[18px] text-balance leading-snug sm:text-[28px] sm:tracking-heading">
        Contract review that shows you the exact clause behind each finding, or
        tells you it could not find one.
      </p>
      <p className="mt-12 text-[15px] text-muted">
        In development. A review aid, not legal advice.
      </p>
    </main>
  );
}
