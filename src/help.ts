import { Command, Help, type CommandUnknownOpts } from "@commander-js/extra-typings";
import { stripVTControlCharacters } from "node:util";
import { version } from "../package.json";

const color = process.stdout.isTTY && process.env.NO_COLOR === undefined && process.env.TERM !== "dumb";
const heading = (text: string) => color ? `\x1b[1m${text}\x1b[22m` : text;
const commandName = (text: string) => color ? `\x1b[36m${text}\x1b[39m` : text;

export function examples(...lines: string[]) {
  return `\n${heading(lines.length === 1 ? "Example:" : "Examples:")}\n${lines.map(line => `  omp-archive ${line}`).join("\n")}`;
}

export const program = new Command("omp-archive")
  .description("Save OMP conversations locally and search them without reopening a session.")
  .usage("<command> [options]")
  .version(version, "-V, --version", "Print the version")
  .helpOption("-h, --help", "Show help for this command")
  .helpCommand(false)
  .enablePositionalOptions()
  .configureOutput({ outputError: (message, write) => write(stripVTControlCharacters(message)) })
  .configureHelp({
    helpWidth: Math.min(process.stdout.columns || 80, 96),
    minWidthToWrap: 16,
    subcommandTerm: cmd => cmd.name(),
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
  .addHelpText("after", `\n${heading("Start here:")}\n  omp-archive scan\n  omp-archive archive --no-extract\n  omp-archive search \"database\"\n\nFor command help, run omp-archive help <command> or add -h.`);

// Commander’s built-in `help` resolves only one level. Keep deep help and error
// hints in sync with the command tree, without maintaining a second list of names.
function navigation(command: CommandUnknownOpts, path: string) {
  command.showHelpAfterError(`Run '${path} --help' for usage and examples.`);
  if (!command.commands.length) return;
  for (const child of command.commands) navigation(child, `${path} ${child.name()}`);
  command.command("help [names...]", { hidden: true }).action((names = []) => {
    let current = command;
    for (const name of names) {
      const next = current.commands.find(sub => sub.name() === name);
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
  if (args.length === 1) {
    const group = program.commands.find(command => command.name() === args[0]);
    if (group?.commands.length) group.help();
  }
  await program.parseAsync(args, { from: "user" });
}
