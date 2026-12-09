// The config files (vite, playwright) run in Node and read process.env. Declaring just that
// avoids adding @types/node as a dependency for one global.
declare const process: { env: Record<string, string | undefined> };
