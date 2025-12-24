{
  description = "FM Stereo Python development environment";

  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-25.11";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.x86_64-linux.default = pkgs.mkShell {
        name = "fm-stereo";

        buildInputs = with pkgs; [
          python312
          python312Packages.numpy
          python312Packages.scipy
          python312Packages.matplotlib
          python312Packages.ipykernel
          python312Packages.jupyter
          python312Packages.notebook
          python312Packages.librosa
        ];

        shellHook = ''
          echo "FM Stereo Python environment ready!"
        '';
      };
    };
}
