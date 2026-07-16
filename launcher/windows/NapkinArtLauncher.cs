using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Napkin Art")]
[assembly: AssemblyDescription("Windows launcher for Napkin Art")]
[assembly: AssemblyProduct("Napkin Art")]
[assembly: AssemblyCompany("Napkin Art contributors")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]

namespace NapkinArt.Launcher
{
    internal sealed class LaunchResult
    {
        public int ExitCode;
        public string LogPath;
    }

    internal sealed class LaunchForm : Form
    {
        private readonly string[] forwardedArguments;
        private readonly Label statusLabel;
        private readonly ProgressBar progressBar;
        private readonly BackgroundWorker worker;
        private Image brandImage;
        private bool launchFinished;

        public int ExitCode { get; private set; }

        public LaunchForm(string[] args)
        {
            forwardedArguments = args;

            Text = "Napkin Art";
            ClientSize = new Size(526, 190);
            BackColor = Color.FromArgb(248, 245, 239);
            ForeColor = Color.FromArgb(45, 42, 38);
            Font = new Font("Segoe UI", 9F, FontStyle.Regular, GraphicsUnit.Point);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ShowInTaskbar = true;

            try
            {
                Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch
            {
                // The launcher remains usable if Windows cannot load the embedded icon.
            }

            PictureBox brandPicture = new PictureBox();
            brandPicture.BackColor = Color.Transparent;
            brandPicture.Location = new Point(24, 20);
            brandPicture.Size = new Size(112, 136);
            brandPicture.SizeMode = PictureBoxSizeMode.Zoom;
            string brandImagePath = Path.Combine(
                AppDomain.CurrentDomain.BaseDirectory,
                "ui",
                "assets",
                "branding",
                "napkin-art-brand-mark.png"
            );
            try
            {
                if (File.Exists(brandImagePath))
                {
                    using (Image sourceImage = Image.FromFile(brandImagePath))
                    {
                        brandImage = new Bitmap(sourceImage);
                    }
                    brandPicture.Image = brandImage;
                }
            }
            catch
            {
                // Branding is decorative; startup must still work if the asset cannot load.
            }
            Controls.Add(brandPicture);

            Label titleLabel = new Label();
            titleLabel.AutoSize = true;
            titleLabel.Font = new Font("Segoe UI Semibold", 23F, FontStyle.Regular, GraphicsUnit.Point);
            titleLabel.ForeColor = Color.FromArgb(167, 76, 49);
            titleLabel.Location = new Point(158, 22);
            titleLabel.Text = "Napkin Art";
            Controls.Add(titleLabel);

            Label subtitleLabel = new Label();
            subtitleLabel.AutoSize = true;
            subtitleLabel.Font = new Font("Segoe UI", 10F, FontStyle.Regular, GraphicsUnit.Point);
            subtitleLabel.ForeColor = Color.FromArgb(91, 84, 76);
            subtitleLabel.Location = new Point(161, 72);
            subtitleLabel.Text = "Local-first illustration for stories and screenplays";
            Controls.Add(subtitleLabel);

            statusLabel = new Label();
            statusLabel.AutoEllipsis = true;
            statusLabel.Location = new Point(161, 111);
            statusLabel.Size = new Size(334, 20);
            statusLabel.Text = "Starting…";
            Controls.Add(statusLabel);

            progressBar = new ProgressBar();
            progressBar.Location = new Point(162, 142);
            progressBar.Size = new Size(332, 6);
            progressBar.Style = ProgressBarStyle.Marquee;
            progressBar.MarqueeAnimationSpeed = 24;
            Controls.Add(progressBar);

            worker = new BackgroundWorker();
            worker.WorkerReportsProgress = true;
            worker.DoWork += RunLauncher;
            worker.ProgressChanged += UpdateStatus;
            worker.RunWorkerCompleted += LaunchCompleted;

            Shown += delegate { worker.RunWorkerAsync(); };
            FormClosing += PreventEarlyClose;
            FormClosed += delegate
            {
                if (brandImage != null)
                {
                    brandImage.Dispose();
                }
            };
        }

        private void PreventEarlyClose(object sender, FormClosingEventArgs eventArgs)
        {
            if (!launchFinished && worker.IsBusy && eventArgs.CloseReason == CloseReason.UserClosing)
            {
                eventArgs.Cancel = true;
            }
        }

        private void RunLauncher(object sender, DoWorkEventArgs eventArgs)
        {
            string root = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory).FullName;
            string launchScript = Path.Combine(root, "launcher", "launch.ps1");
            string logDirectory = Path.Combine(root, "artifacts", "logs");
            string logPath = Path.Combine(logDirectory, "launcher.log");

            if (!File.Exists(launchScript))
            {
                throw new FileNotFoundException(
                    "Napkin Art's launch script is missing. Restore the launcher folder and try again.",
                    launchScript
                );
            }

            Directory.CreateDirectory(logDirectory);
            worker.ReportProgress(0, "Checking the local environment…");

            ProcessStartInfo startInfo = new ProcessStartInfo();
            startInfo.FileName = "powershell.exe";
            startInfo.Arguments = BuildPowerShellArguments(launchScript, forwardedArguments);
            startInfo.WorkingDirectory = root;
            startInfo.UseShellExecute = false;
            startInfo.CreateNoWindow = true;
            startInfo.RedirectStandardOutput = true;
            startInfo.RedirectStandardError = true;
            startInfo.EnvironmentVariables["NAPKIN_ART_SILENT_LAUNCH"] = "1";

            object logLock = new object();
            using (StreamWriter log = new StreamWriter(logPath, false, new UTF8Encoding(false)))
            using (Process process = new Process())
            {
                log.AutoFlush = true;
                log.WriteLine("Napkin Art launcher - {0:u}", DateTime.UtcNow);
                log.WriteLine("Working directory: {0}", root);
                log.WriteLine();

                process.StartInfo = startInfo;
                process.OutputDataReceived += delegate(object outputSender, DataReceivedEventArgs outputEvent)
                {
                    if (outputEvent.Data == null)
                    {
                        return;
                    }
                    lock (logLock)
                    {
                        log.WriteLine(outputEvent.Data);
                    }
                    ReportFriendlyStatus(outputEvent.Data);
                };
                process.ErrorDataReceived += delegate(object errorSender, DataReceivedEventArgs errorEvent)
                {
                    if (errorEvent.Data == null)
                    {
                        return;
                    }
                    lock (logLock)
                    {
                        log.WriteLine(errorEvent.Data);
                    }
                };

                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                process.WaitForExit();
                process.WaitForExit();

                LaunchResult result = new LaunchResult();
                result.ExitCode = process.ExitCode;
                result.LogPath = logPath;
                eventArgs.Result = result;
            }
        }

        private void ReportFriendlyStatus(string line)
        {
            if (line.IndexOf("Preparing Napkin Art environment", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                worker.ReportProgress(0, "Preparing Napkin Art for first use…");
            }
            else if (line.IndexOf("pip install", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                worker.ReportProgress(0, "Installing required components…");
            }
            else if (line.IndexOf("Using Napkin Art environment", StringComparison.OrdinalIgnoreCase) >= 0 ||
                     line.IndexOf("Writing environment version", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                worker.ReportProgress(0, "Starting Napkin Art…");
            }
        }

        private void UpdateStatus(object sender, ProgressChangedEventArgs eventArgs)
        {
            string message = eventArgs.UserState as string;
            if (!String.IsNullOrEmpty(message))
            {
                statusLabel.Text = message;
            }
        }

        private void LaunchCompleted(object sender, RunWorkerCompletedEventArgs eventArgs)
        {
            launchFinished = true;
            progressBar.Style = ProgressBarStyle.Continuous;
            progressBar.Value = 100;

            if (eventArgs.Error != null)
            {
                ExitCode = 1;
                MessageBox.Show(
                    this,
                    eventArgs.Error.Message,
                    "Napkin Art could not start",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                Close();
                return;
            }

            LaunchResult result = (LaunchResult)eventArgs.Result;
            ExitCode = result.ExitCode;
            if (result.ExitCode != 0)
            {
                DialogResult choice = MessageBox.Show(
                    this,
                    "Napkin Art could not start. The launcher log may contain more detail.\n\nOpen the log now?",
                    "Napkin Art could not start",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Error
                );
                if (choice == DialogResult.Yes)
                {
                    try
                    {
                        Process.Start(result.LogPath);
                    }
                    catch
                    {
                        MessageBox.Show(this, result.LogPath, "Launcher log", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    }
                }
            }

            Close();
        }

        private static string BuildPowerShellArguments(string scriptPath, string[] args)
        {
            List<string> parts = new List<string>();
            parts.Add("-NoLogo");
            parts.Add("-NoProfile");
            parts.Add("-NonInteractive");
            parts.Add("-ExecutionPolicy");
            parts.Add("Bypass");
            parts.Add("-File");
            parts.Add(QuoteArgument(scriptPath));
            foreach (string argument in args)
            {
                parts.Add(QuoteArgument(argument));
            }
            return String.Join(" ", parts.ToArray());
        }

        private static string QuoteArgument(string value)
        {
            if (value.Length > 0 && value.IndexOfAny(new char[] { ' ', '\t', '\n', '\v', '"' }) < 0)
            {
                return value;
            }

            StringBuilder quoted = new StringBuilder();
            quoted.Append('"');
            int backslashes = 0;
            foreach (char character in value)
            {
                if (character == '\\')
                {
                    backslashes++;
                    continue;
                }

                if (character == '"')
                {
                    quoted.Append('\\', backslashes * 2 + 1);
                    quoted.Append('"');
                    backslashes = 0;
                    continue;
                }

                quoted.Append('\\', backslashes);
                backslashes = 0;
                quoted.Append(character);
            }
            quoted.Append('\\', backslashes * 2);
            quoted.Append('"');
            return quoted.ToString();
        }
    }

    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            LaunchForm form = new LaunchForm(args);
            Application.Run(form);
            return form.ExitCode;
        }
    }
}
