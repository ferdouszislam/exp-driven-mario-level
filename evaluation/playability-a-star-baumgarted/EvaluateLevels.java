import agents.robinBaumgarten.Agent;
import engine.core.MarioAgentEvent;
import engine.core.MarioGame;
import engine.core.MarioResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;

class EvaluateLevels {
    public static void main(String[] args) throws Exception {
        Path levelDirectory = Path.of(args[0]);
        int inGameSeconds = Integer.parseInt(args[1]);
        List<Path> levels;
        try (Stream<Path> paths = Files.list(levelDirectory)) {
            levels = paths.sorted().collect(Collectors.toList());
        }

        for (Path level : levels) {
            String levelText = Files.readString(level);
            MarioResult result = new MarioGame().runGame(new Agent(), levelText, inGameSeconds, 0, false);
            double farthestX = result.getAgentEvents().stream()
                .mapToDouble(MarioAgentEvent::getMarioX)
                .max()
                .orElse(0);
            System.out.println(level.getFileName() + "\t" + result.getGameStatus().name()
                + "\t" + result.getCompletionPercentage() + "\t" + farthestX);
        }
    }
}
