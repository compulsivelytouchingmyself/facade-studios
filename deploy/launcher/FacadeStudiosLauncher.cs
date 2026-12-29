using System;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace FacadeStudiosLauncher
{
    internal static class Program
    {
        private const string InstallUrl =
            "https://raw.githubusercontent.com/compulsivelytouchingmyself/facade-studios/main/install.sh";

        private static int Main(string[] args)
        {
            Console.Title = "Facade Studios Launcher";
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("============================================");
            Console.WriteLine("  Facade Studios — Cloud GPU Launcher");
            Console.WriteLine("============================================");
            Console.ResetColor();
            Console.WriteLine();

            bool tunnelOnly = false;
            string rawInput = "";
            foreach (string arg in args)
            {
                if (string.Equals(arg, "--tunnel-only", StringComparison.OrdinalIgnoreCase))
                {
                    tunnelOnly = true;
                }
                else if (string.IsNullOrWhiteSpace(rawInput))
                {
                    rawInput = arg;
                }
            }

            try
            {
                if (string.IsNullOrWhiteSpace(rawInput))
                {
                    Console.WriteLine("Paste the SSH command from your cloud GPU provider and press Enter.");
                    Console.ForegroundColor = ConsoleColor.DarkGray;
                    Console.WriteLine("Example: ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080");
                    Console.ResetColor();
                    Console.Write("SSH command: ");
                    rawInput = Console.ReadLine() ?? "";
                }

                string userHost;
                string port;
                ParseSshCommand(rawInput, out userHost, out port);

                if (!tunnelOnly)
                {
                    Console.WriteLine();
                    Console.ForegroundColor = ConsoleColor.Cyan;
                    Console.WriteLine("[facade] Connecting to " + userHost + ":" + port + " and running installer...");
                    Console.ResetColor();
                    string remoteCmd = "curl -fsSL " + InstallUrl + " | bash";
                    int installExit = RunProcess(
                        "ssh",
                        "-o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p " + port + " " + userHost + " \"" + remoteCmd + "\""
                    );
                    if (installExit != 0)
                    {
                        throw new InvalidOperationException("Remote installation exited with code " + installExit + ".");
                    }
                }

                Console.WriteLine();
                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine("[facade] Opening http://127.0.0.1:7860");
                Console.ResetColor();
                Console.ForegroundColor = ConsoleColor.DarkGray;
                Console.WriteLine("[facade] Keep this window open while using the Studio. Press Ctrl+C to close the tunnel.");
                Console.ResetColor();

                TryOpenBrowser("http://127.0.0.1:7860");

                return RunProcess(
                    "ssh",
                    "-o ServerAliveInterval=30 -o ServerAliveCountMax=6 -N -L 7860:127.0.0.1:7860 -p " + port + " " + userHost
                );
            }
            catch (Exception ex)
            {
                Console.WriteLine();
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("[facade] Error: " + ex.Message);
                Console.ResetColor();
                Console.WriteLine("Press Enter to exit...");
                Console.ReadLine();
                return 1;
            }
        }

        private static void ParseSshCommand(string input, out string userHost, out string port)
        {
            string trimmed = (input ?? "").Trim();
            if (string.IsNullOrEmpty(trimmed))
            {
                throw new ArgumentException("No SSH command provided.");
            }

            Match hostMatch = Regex.Match(trimmed, @"(?<!\S)([A-Za-z0-9._-]+@[A-Za-z0-9._:-]+)(?!\S)");
            if (!hostMatch.Success)
            {
                throw new ArgumentException("Could not find user@host in the SSH command.");
            }
            userHost = hostMatch.Groups[1].Value;

            Match portMatch = Regex.Match(trimmed, @"(?:^|\s)-p\s+(\d+)");
            port = portMatch.Success ? portMatch.Groups[1].Value : "22";
        }

        private static int RunProcess(string fileName, string arguments)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                UseShellExecute = false
            };
            using (Process proc = Process.Start(psi))
            {
                if (proc == null)
                {
                    throw new InvalidOperationException("Failed to start " + fileName + ".");
                }
                proc.WaitForExit();
                return proc.ExitCode;
            }
        }

        private static void TryOpenBrowser(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = url,
                    UseShellExecute = true
                });
            }
            catch
            {
                // Ignore if browser launch is unavailable.
            }
        }
    }
}
