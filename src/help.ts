import { Command, Help, type CommandUnknownOpts } from "@commander-js/extra-typings";
import { stripVTControlCharacters } from "node:util";
import { version } from "../package.json";

const color = process.stdout.isTTY && process.env.NO_COLOR === undefined && process.env.TERM !== "dumb";
const heading = (text: string) => color ? `\x1b[1m${text}\x1b[22m` : text;
const commandName = (text: string) => color ? `\x1b[36m${text}\x1b[39m` : text;

/** The preferred executable name. `omp-archive` runs the same program. */
export const NAME = "ompa";

export function examples(...lines: string[]) {
  return `\n${heading(lines.length === 1 ? "Example:" : "Examples:")}\n${lines.map(line => `  ${NAME} ${line}`).join("\n")}`;
}

export const program = new Command(NAME)
  .description("Save OMP conversations locally, then search them after the original sessions are gone.")
  .usage("<command> [options]")
  .version(version, "-V, --version", "Print the version")
  .helpOption("-h, --help", "Show help for this command")
  .helpCommand(false)
  .enablePositionalOptions()
  .configureOutput({ outputError: (message, write) => write(stripVTControlCharacters(message)) })
  .configureHelp({
    helpWidth: Math.min(process.stdout.columns || 80, 96),
    minWidthToWrap: 16,
    subcommandTerm: cmd => [cmd.name(), ...cmd.aliases()].join(", "),
    styleTitle: heading,
    styleCommandText: commandName,
    styleSubcommandText: commandName,
    optionTerm: option => option.short ? option.flags : `    ${option.flags}`,
    formatItem(term, termWidth, description, helper) {
      const width = helper.helpWidth ?? 80;
      if (width - termWidth >= 26) return Help.prototype.formatItem.call(helper, term, termWidth, description, helper);
      const wrapped = helper.boxWrap(description, width - 4).replaceAll("\n", "\n    ");
      return `  ${term.trimStart()}\n    ${wrapped}`;
    },
  })
  .addHelpText("after", `\n${heading("Start here:")}
  ${NAME} source scan
  ${NAME} source import --no-extract
  ${NAME} fact search lamp,light bulb
  ${NAME} ask "Which desk lamp did I pick?"

For command help, run ${NAME} help <command> [subcommand] or add -h.
The omp-archive command runs the same program.`);

/** A command group: running it without a subcommand shows its help. */
export function group(parent: CommandUnknownOpts, name: string, summary: string, description: string, ...example: string[]) {
  const cmd = parent.command(name).usage("<command> [options]").summary(summary).description(description);
  if (example.length) cmd.addHelpText("after", examples(...example));
  return cmd;
}

// Commander’s built-in `help` resolves only one level. Keep deep help and error
// hints in sync with the command tree, without maintaining a second list of names.
function navigation(command: CommandUnknownOpts, path: string) {
  command.showHelpAfterError(`Run '${path} --help' for usage and examples.`);
  if (!command.commands.length) return;
  for (const child of command.commands) navigation(child, `${path} ${child.name()}`);
  command.command("help [names...]", { hidden: true }).action((names = []) => {
    let current = command;
    for (const name of names) {
      const next = current.commands.find(sub => sub.name() === name || sub.aliases().includes(name));
      if (!next) return current.error(`error: unknown command '${name}'`);
      current = next;
    }
    current.help();
  });
}

export async function runCli(args: string[]) {
  navigation(program, program.name());
  // A bare command group is a request to browse, not a usage error.
  if (!args.length) program.help();
  let current: CommandUnknownOpts = program;
  for (const [index, name] of args.entries()) {
    const next = current.commands.find(sub => sub.name() === name);
    if (!next) break;
    current = next;
    if (index === args.length - 1 && current.commands.length) current.help();
  }
  await program.parseAsync(args, { from: "user" });
}
