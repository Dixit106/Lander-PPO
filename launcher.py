import os 
import sys 
import runpy
from rich.console import Console 
from rich.panel import Panel 

#pointing the working directory to PyInstallr's temp bundle folder when running as exe
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    os.chdir(sys._MEIPASS)

console = Console()

def main():
    while True:
        console.clear()
        console.print(
            Panel.fit(
                "[bold cyan] Lander-PPO :: Flight Control Launcher[/bold cyan]\n"
                "[dim] Select a mode to run (close the simulation window or press Ctrl+C to return)[/dim]",
                border_style="cyan",
            )
        )
        console.print(" [bold yellow][1][/bold yellow] Human Play (Manual Rocket Control)")
        console.print(" [bold yellow][2][/bold yellow] Hurricane Wind Stress Test (AI Agent Version)")
        console.print(" [bold yellow][3][/bold yellow] Planetary Gravity Evaluation (Moon/Mars/Earth)")
        console.print(" [bold red][0][/bold red] Exit\n")

        choice = input("Enter option (0-3): ").strip()

        try:
            if choice == "1":
                import human_play 
                human_play.main()
            elif choice == "2":
                import evaluate_wind
                evaluate_wind.main()
                input("\nPress Enter to return to menu...")
            elif choice == "3":
                #evaluate_gravity runs top to bottom on execution 
                runpy.run_path("evaluate_gravity.py", run_name="__main__")
                input("\nPress Enter to return to menu...")
            elif choice == "0":
                break 
            else:
                console.print("[red]Invalid option. Choose 0, 1, 2 or 3.[/red]")
                input("Press Enter to continue..")
        except Exception as e:
            console.print(f"\n[bold red]Error during simulation:[/bold red] {e}")
            input("Press Enter to return to menu...")

if __name__ == "__main__":
    main()